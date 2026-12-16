"""Preprocess or train LookAroundNet-modified."""

import argparse
import math
import os
from pathlib import Path
import time


def default_config():
    return {
        # Filtering parameters
        "high_pass": 0.5,
        "low_pass": 64,
        "notch": 60,
        "sampling_rate": 128,

        # EEG montage
        "active": [
            "Fp2", "F4", "C4", "P4", "Fp1", "F3",
            "C3", "P3", "Fp2", "F8", "T4", "T6",
            "Fp1", "F7", "T3", "T5", "Fz", "Cz"
        ],
        "reference": [
            "F4", "C4", "P4", "O2", "F3", "C3",
            "P3", "O1", "F8", "T4", "T6", "O2",
            "F7", "T3", "T5", "O1", "Cz", "Pz"
        ],

        # Model & windowing parameters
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

        # Training parameters
        "learning_rate": 5e-4,
        "batch_size": 512,
        "critic_lr": 1e-4,
        "lambda1": 0.1,
        "lambda2": 1.0,
        "lambda3": 0.1,
        "lambda_graph": 0.1,
        "num_epochs": 200,
        "threshold": 0.85,
    }


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def nonnegative_int(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return value


def runtime_hours(text):
    hours = float(text)
    if not math.isfinite(hours) or hours <= 0:
        raise argparse.ArgumentTypeError("must be a positive, finite number of hours")
    return hours


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preprocess", "train", "full"), required=True)
    parser.add_argument("--train-glob", help="recursive EDF glob for the training split")
    parser.add_argument("--val-glob", help="recursive EDF glob for the validation split")
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--workers", type=positive_int, default=os.environ.get("WORKERS", "32"),
                        help="preprocessing processes (default: WORKERS or 32)")
    parser.add_argument("--force-recompute", action="store_true")
    parser.add_argument("--verify-cache", action="store_true", help="verify all cached array checksums")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--resume", nargs="?", const=True, type=Path,
                        help="resume from last_checkpoint.pt in --checkpoint-dir or an explicit path")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--loader-workers", type=nonnegative_int, default=0)
    parser.add_argument("--prefetch-factor", type=positive_int, default=2)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True,
                        help="pin batches when using CUDA")
    parser.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", nargs="?", const="auto", choices=("auto", "off", "bf16", "fp16"),
                        help="CUDA mixed precision for the temporal encoder (default: off)")
    parser.add_argument("--epochs", type=positive_int, help="total epoch count (default: 200)")
    parser.add_argument("--batch-size", type=positive_int, help="examples per batch (default: 512)")
    parser.add_argument("--seed", type=nonnegative_int, help="optional initial RNG seed")
    parser.add_argument("--max-runtime-hours", type=runtime_hours,
                        help="stop training at a safe boundary before the job limit")
    return parser


def execute(args):
    started_at = time.monotonic()
    hours = args.max_runtime_hours
    if hours is None and args.mode == "full":
        hours = 11.5
    deadline = started_at + hours * 3600 if hours is not None else math.inf
    if args.mode != "train" or args.loader_workers:
        # Spawn workers inherit this before NumPy, SciPy, MNE or Torch can initialize.
        for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[variable] = "1"

    from cache import SPLITS, load_cached_splits, preprocess_splits

    config = default_config()
    prepared = None
    if args.mode != "train":
        from splits import resolve_splits

        paths = resolve_splits(os.environ.get("BIDS"), args.train_glob, args.val_glob)
        prepared = preprocess_splits(args.cache_dir, paths, config, args.workers,
                                     args.force_recompute, args.verify_cache, deadline=deadline)
        if args.mode == "preprocess" or prepared is None:
            return
    if prepared is not None and time.monotonic() >= deadline:
        print("Runtime budget exhausted before training. The cache is available for the next run.")
        return

    from training import select_device, train

    device = select_device("cuda" if args.mode == "full" else args.device)
    options = {"workers": args.loader_workers, "pin_memory": args.pin_memory and device.type == "cuda",
               "persistent_workers": args.persistent_workers, "prefetch_factor": args.prefetch_factor}
    data, identity = load_cached_splits(args.cache_dir, config, SPLITS, args.verify_cache)
    if prepared is not None and identity["manifest"] != prepared:
        raise ValueError("Cache manifest changed between preprocessing and training")
    if hours is not None:
        hours = max(0, (deadline - time.monotonic()) / 3600)
    resume_path = args.checkpoint_dir / "last_checkpoint.pt" if args.resume is True else args.resume
    train(data, identity, config, device, options, args.checkpoint_dir,
          resume_path=resume_path, amp=args.amp, seed=args.seed,
          max_hours=hours, num_epochs=args.epochs, batch_size=args.batch_size)


def main(argv=None):
    parser = argument_parser()
    args = parser.parse_args(argv)
    globs = (args.train_glob, args.val_glob)
    if args.mode == "train" and (any(globs) or args.force_recompute):
        parser.error("dataset globs and --force-recompute require preprocess or full mode")
    if args.mode == "preprocess" and args.device == "cuda":
        parser.error("preprocess always uses the CPU")
    if args.mode == "full" and args.device == "cpu":
        parser.error("full mode requires CUDA")
    if args.mode == "preprocess" and (args.resume is not None or args.amp is not None):
        parser.error("--resume and --amp require train or full mode")
    if args.seed is not None and args.seed >= 2 ** 32:
        parser.error("--seed must be below 2**32")
    try:
        execute(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
