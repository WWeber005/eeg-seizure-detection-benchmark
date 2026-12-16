"""Patient assignment and EDF ordering from lookaroundnet-main."""

from collections import defaultdict
import glob
import os
import random


SPLIT_RATIOS = {"train": 0.86, "val": 0.08, "test": 0.06}


def subject_for(recording):
    return next((part for part in recording.split(os.sep) if part.startswith("sub-")),
                os.path.dirname(recording))


def split_by_subject(data_dir, ratios, seed=42):
    """
    Répartit les EDF par patient, selon participants.tsv quand le split y figure.
    """
    all_files = sorted(
        f for f in glob.glob(os.path.join(data_dir, "**", "*_eeg.edf"), recursive=True)
        if not os.path.basename(f).startswith("._")  # fichiers cachés macOS
    )
    if not all_files:
        raise FileNotFoundError(f"Aucun fichier *_eeg.edf trouvé dans {data_dir}")

    # Regrouper les fichiers par patient (nom du dossier qui commence par "sub-")
    files_by_subject = defaultdict(list)
    for f in all_files:
        subject = subject_for(f)
        files_by_subject[subject].append(f)

    n = len(files_by_subject)
    print(f"Nombre total de patients : {n} ({len(all_files)} fichiers .edf)")

    participants_path = os.path.join(data_dir, "participants.tsv")
    if os.path.exists(participants_path):
        import pandas as pd

        participants = pd.read_csv(participants_path, sep="\t")
        if "split" in participants.columns:
            split_of_subject = dict(zip(participants["participant_id"], participants["split"]))
            print("Split officiel trouvé dans participants.tsv :", participants["split"].value_counts().to_dict())
            train_files, val_files, test_files = [], [], []
            for subject, files in files_by_subject.items():
                split = split_of_subject.get(subject)
                if split == "train":
                    train_files.extend(files)
                elif split in ("dev", "val"):
                    val_files.extend(files)
                elif split in ("eval", "test"):
                    test_files.extend(files)
            print(f"Fichiers -> train: {len(train_files)}, val: {len(val_files)}, test: {len(test_files)}")
            return train_files, val_files, test_files

    def n_per_split(total):
        n_test = max(1, round(ratios["test"] * total))
        n_val = max(1, round(ratios["val"] * total))
        return total - n_val - n_test, n_val, n_test

    if n < 3:
        raise ValueError("At least three patients are required for an automatic train/val/test split")

    subjects = sorted(files_by_subject)
    random.Random(seed).shuffle(subjects)
    n_train, n_val, n_test = n_per_split(n)

    train_subj = subjects[:n_train]
    val_subj = subjects[n_train:n_train + n_val]
    test_subj = subjects[n_train + n_val:]

    def files_of(subjs):
        return [f for s in subjs for f in files_by_subject[s]]

    print(f"Patients -> train: {len(train_subj)}, val: {len(val_subj)}, test: {len(test_subj)}")
    return files_of(train_subj), files_of(val_subj), files_of(test_subj)


def resolve_splits(data_dir, train_glob, val_glob):
    # Explicit manual globs can define a dataset without an automatic split.
    splits = {}
    if data_dir is not None or not (train_glob and val_glob):
        if data_dir is None:
            data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "tuh")
        splits = dict(zip(("train", "val", "test"), split_by_subject(data_dir, SPLIT_RATIOS), strict=True))
    for split, pattern in (("train", train_glob), ("val", val_glob)):
        if pattern:
            splits[split] = sorted(f for f in glob.glob(pattern, recursive=True)
                                   if not os.path.basename(f).startswith("._"))
    return splits
