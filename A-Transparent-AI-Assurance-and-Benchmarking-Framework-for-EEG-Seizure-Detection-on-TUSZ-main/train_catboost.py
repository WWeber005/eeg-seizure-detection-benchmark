# Retrain the 3 CatBoost ensembles of the ESL baseline (base, full, sens)
# The settings of each model are read from the ESL file models/models_inventory.csv
# python scripts/train_catboost.py --features ../data/features/tuh_features.parquet --esl_repo <ESL repo> --out models_ours
import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score


parser = argparse.ArgumentParser()
parser.add_argument("--features", required=True)
parser.add_argument("--esl_repo", required=True)
parser.add_argument("--out", default="models_ours")
parser.add_argument("--folds", type=int, default=10)
parser.add_argument("--threads", type=int, default=-1)
args = parser.parse_args()

ESL_MODELS = os.path.join(args.esl_repo, "models")
os.makedirs(args.out, exist_ok=True)

# to reuse the context function of the ESL
sys.path.insert(0, args.esl_repo)
from infer import add_temporal_context_features

# settings of every ESL model (one row per model)
inventory = pd.read_csv(os.path.join(ESL_MODELS, "models_inventory.csv"))
inventory = inventory.set_index("model")


#Load the data
if args.features.endswith(".csv"):
    df = pd.read_csv(args.features)
else:
    df = pd.read_parquet(args.features)

# add the context of the 7 windows before and after
df = add_temporal_context_features(df, k=7, group_col="file_id")
df = df.reset_index(drop=True)

# feature lists used by the ESL
base_features = open(os.path.join(ESL_MODELS, "feature_cols_base.txt")).read().split()
full_features = open(os.path.join(ESL_MODELS, "feature_cols_full.txt")).read().split()

# labels (1 = seizure, 0 = no seizure)
y = df["label"].values

# patient of each window: "sub-000_ses-00_..." -> "sub-000"
patient = df["file_id"].str.split("_").str[0].values
all_patients = np.unique(patient)

n_folds = min(args.folds, len(all_patients))
if n_folds < 2:
    sys.exit("need at least 2 patients")

print("windows:", len(df))
print("seizure windows:", y.sum())
print("patients:", len(all_patients))


def split_patients_into_folds(repeat):
    #Give each window a fold number. All windows of a patient get the same fold.
    rng = np.random.default_rng(repeat)
    shuffled_patients = rng.permutation(all_patients)

    fold_of_patient = {}
    for i, p in enumerate(shuffled_patients):
        fold_of_patient[p] = i % n_folds

    folds = np.array([fold_of_patient[p] for p in patient])
    return folds


def seizure_weight(y_train):
    #Seizures are rare, so the model gives them more weight (between 10 and 15).
    n_normal = (y_train == 0).sum()
    n_seizure = (y_train == 1).sum()
    weight = n_normal / max(n_seizure, 1)
    return min(max(weight, 10), 15)


def make_model(model_name, weight):
    #CatBoost model with the same settings as the ESL model of the same name.
    settings = inventory.loc[model_name]

    return CatBoostClassifier(
        iterations=int(settings["iterations"]),
        learning_rate=float(settings["learning_rate"]),
        depth=int(settings["depth"]),
        l2_leaf_reg=float(settings["l2_leaf_reg"]),
        random_strength=float(settings["random_strength"]),
        random_seed=int(settings["random_seed"]),
        class_weights=[1, weight],
        eval_metric="AUC",
        od_type="Iter",
        od_wait=200,             # stop if no improvement for 200 trees
        use_best_model=True,
        thread_count=args.threads,
        verbose=0,
    )


def train_ensemble(name, features, n_repeats):
    #Train one ensemble and return the predicted probability of each window.
    X = df[features].astype(np.float32).replace([np.inf, -np.inf], np.nan).values
    all_probs = []

    for repeat in range(1, n_repeats + 1):
        folds = split_patients_into_folds(repeat)
        probs = np.zeros(len(df))

        for fold in range(n_folds):
            # test = patients of this fold, train = all the others
            is_test = folds == fold
            X_train, y_train = X[~is_test], y[~is_test]
            X_test, y_test = X[is_test], y[is_test]

            model_name = f"cb_{name}_r{repeat}_fold{fold + 1:02d}.cbm"
            model_path = f"{args.out}/{model_name}"

            if os.path.exists(model_path):
                # already trained before an interruption: reload it instead of training again
                model = CatBoostClassifier()
                model.load_model(model_path)
                print(f"{model_name}  ->  already trained, reloaded")
            else:
                model = make_model(model_name, seizure_weight(y_train))
                model.fit(X_train, y_train, eval_set=(X_test, y_test))
                # save to a temporary file first, so a save cut in the middle is never taken for a finished model
                model.save_model(model_path + ".tmp", format="cbm")
                os.replace(model_path + ".tmp", model_path)
                print(f"{model_name}  ->  {model.tree_count_} trees")

            probs[is_test] = model.predict_proba(X_test)[:, 1]

        all_probs.append(probs)

    return np.mean(all_probs, axis=0)



# Train the 3 ensembles
prob_base = train_ensemble("base", base_features, n_repeats=2)
prob_full = train_ensemble("full", full_features, n_repeats=2)
prob_sens = train_ensemble("sens", full_features, n_repeats=1)

# final prediction = average of the 3 ensembles
prob = (prob_base + prob_full + prob_sens) / 3



#Results (each window is predicted by models that never saw its patient)
threshold = float(open(os.path.join(ESL_MODELS, "best_threshold.txt")).read())
predicted_seizure = prob >= threshold

sensitivity = predicted_seizure[y == 1].mean()      # seizure windows found
specificity = (~predicted_seizure[y == 0]).mean()   # normal windows correctly ignored

print()
print("threshold:", threshold)
print("sensitivity:", round(sensitivity, 3))
print("specificity:", round(specificity, 3))
print("AUROC:", round(roc_auc_score(y, prob), 3))


for file in ["feature_cols_base.txt", "feature_cols_full.txt", "best_threshold.txt", "event_params.json"]:
    shutil.copy(os.path.join(ESL_MODELS, file), args.out)

df["prob"] = prob
df[["file_id", "start_sec", "end_sec", "label", "prob"]].to_csv(f"{args.out}/predictions.csv", index=False)
print("saved in", args.out)