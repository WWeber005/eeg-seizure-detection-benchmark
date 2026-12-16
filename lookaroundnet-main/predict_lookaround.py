import argparse
import glob
import importlib.util
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dataset import EDFDataset
from models import LookAroundNet
from preprocess import get_eeg, load_edf

warnings.filterwarnings("ignore", message="filter_length")

SCRIPT_DIR = Path(__file__).resolve().parent
MODIFIED_DIR = SCRIPT_DIR.parent / "lookaroundnet-modified"

CONFIG = {
    "high_pass": 0.5,
    "low_pass": 64,
    "sampling_rate": 128,
    "active": ["Fp2", "F4", "C4", "P4", "Fp1", "F3", "C3", "P3", "Fp2",
               "F8", "T4", "T6", "Fp1", "F7", "T3", "T5", "Fz", "Cz"],
    "reference": ["F4", "C4", "P4", "O2", "F3", "C3", "P3", "O1", "F8",
                  "T4", "T6", "O2", "F7", "T3", "T5", "O1", "Cz", "Pz"],
    "block_size": 16,
    "look_behind_size": 32,
    "look_ahead_size": 32,
    "overlap_size": 14,
    "patch_size": 48,
    "embedding_dim": 96,
    "num_heads": 3,
    "num_transformer_layers": 3,
    "num_cnn_layers": 2,
    "hidden_dim": 384,
}
BATCH_SIZE = 512


def list_files(bids_dir):
    return sorted(
        f for f in glob.glob(os.path.join(bids_dir, "**", "*_eeg.edf"), recursive=True)
        if not os.path.basename(f).startswith("._")
    )


def load_modified_class():
    sys.path.append(str(MODIFIED_DIR))
    spec = importlib.util.spec_from_file_location("models_modified", MODIFIED_DIR / "models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LookAroundNet


def load_model(kind, checkpoint_path, device):
    window = CONFIG["block_size"] + CONFIG["look_behind_size"] + CONFIG["look_ahead_size"]
    max_seq_len = window * CONFIG["sampling_rate"] // CONFIG["patch_size"]
    model_class = LookAroundNet if kind == "original" else load_modified_class()
    model = model_class(len(CONFIG["active"]), CONFIG["patch_size"], CONFIG["patch_size"],
                        CONFIG["embedding_dim"], CONFIG["num_heads"], CONFIG["num_transformer_layers"],
                        CONFIG["num_cnn_layers"], CONFIG["hidden_dim"], 2, max_seq_len)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    weights = checkpoint["model_state_dict"] if kind == "original" else checkpoint["model"]
    model.load_state_dict(weights)
    print(f"{kind}: {checkpoint_path} (epoch {checkpoint['epoch']})")
    return model.to(device).eval()


def preprocess_one(file_path, notch):
    # Same filtering and montage as training, but the annotations are never read:
    # predictions do not need them, and some recordings have no _events.tsv.
    eeg_raw, sampling_rate, channel_names = load_edf(file_path)
    eeg = get_eeg(eeg_raw, CONFIG["high_pass"], CONFIG["low_pass"], notch, CONFIG["sampling_rate"],
                  sampling_rate, channel_names, CONFIG["active"], CONFIG["reference"])

    n_samples = eeg.shape[1]
    last_block_start = n_samples - CONFIG["block_size"] * CONFIG["sampling_rate"] + 1
    indices = {"sz": [], "non_sz": [], "mixed": []}
    if last_block_start > 0:
        indices["non_sz"].append(range(0, last_block_start))

    rec = {"eeg": eeg.astype(np.float32), "targets": np.zeros(n_samples), "indices": indices}
    return file_path, rec


def average_per_second(block_starts, block_probs, n_seconds):
    # Each block covers block_size seconds; overlapping blocks are averaged second by second.
    prob_sum = np.zeros(n_seconds)
    prob_count = np.zeros(n_seconds)
    for start_second, prob in zip(block_starts, block_probs):
        prob_sum[start_second:start_second + CONFIG["block_size"]] += prob
        prob_count[start_second:start_second + CONFIG["block_size"]] += 1
    return prob_sum / np.maximum(prob_count, 1)


def predict_recording(model, rec, device):
    dataset = EDFDataset({"rec": rec}, CONFIG["block_size"], CONFIG["look_behind_size"],
                         CONFIG["look_ahead_size"], CONFIG["overlap_size"], CONFIG["sampling_rate"],
                         overlap=True, eval=True)
    block_ids = dataset._get_all_block_ids()
    block_starts, block_probs = [], []

    for batch_start in range(0, len(block_ids), BATCH_SIZE):
        batch_ids = block_ids[batch_start:batch_start + BATCH_SIZE]
        blocks = [dataset._get_block(rec_id, index)[0] for rec_id, index in batch_ids]
        inputs = torch.from_numpy(np.stack(blocks)).to(device, torch.float)
        with torch.no_grad():
            probs = model(inputs).softmax(dim=1)[:, 1].cpu().numpy()
        block_starts += [index // CONFIG["sampling_rate"] for _, index in batch_ids]
        block_probs += probs.tolist()

    n_seconds = len(rec["targets"]) // CONFIG["sampling_rate"]
    return average_per_second(block_starts, block_probs, n_seconds), len(block_ids)


parser = argparse.ArgumentParser()
parser.add_argument("--bids", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--original", help="best model of lookaroundnet-main (.pt)")
parser.add_argument("--modified", help="best_model.pt of lookaroundnet-modified")
parser.add_argument("--workers", type=int, default=8)
parser.add_argument("--notch", type=int, default=60, help="mains frequency: 60 for TUSZ (USA), 50 for Europe")
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
models = {}
if args.original:
    models["lookaroundnet_original"] = load_model("original", args.original, device)
if args.modified:
    models["lookaroundnet_modified"] = load_model("modified", args.modified, device)
if not models:
    parser.error("give --original and/or --modified")

for name in models:
    os.makedirs(os.path.join(args.out, name), exist_ok=True)


def output_path(name, file_path):
    return os.path.join(args.out, name, Path(file_path).name.replace("_eeg.edf", "_probs.csv"))


files = list_files(args.bids)
todo = [f for f in files if not all(os.path.exists(output_path(name, f)) for name in models)]
print(f"{len(files)} recordings, {len(todo)} still to do, notch {args.notch} Hz, device {device}")

too_short = []
done = 0
chunk_size = 2 * args.workers
with ProcessPoolExecutor(max_workers=args.workers) as executor:
    for chunk_start in range(0, len(todo), chunk_size):
        chunk = todo[chunk_start:chunk_start + chunk_size]
        for file_path, rec in executor.map(partial(preprocess_one, notch=args.notch), chunk):
            for name, model in models.items():
                probs, n_blocks = predict_recording(model, rec, device)
                predictions = pd.DataFrame({"second": np.arange(len(probs)), "probability": probs})
                predictions.to_csv(output_path(name, file_path), index=False, float_format="%.5f")
            if n_blocks == 0:
                too_short.append(Path(file_path).name)
            done += 1
        print(f"{done}/{len(todo)} recordings done", flush=True)

print(f"Finished. Recordings shorter than {CONFIG['block_size']} s (probability 0 everywhere): {too_short}")