# LookAroundNet-modified

This repository contains an implementation of [LookAroundNet](https://arxiv.org/abs/2601.06016) and a loss function adapted from [IRENE's `loss.py`](https://github.com/LabRAI/IRENE/blob/main/model/loss.py) to work with the modified LookAroundNet model.

## LookAroundNet-modified on EPFL RCP

The CPU job reads BIDS EDF/TSV pairs and publishes a recording cache on scratch. The GPU job
reads the cached train and validation splits, validates each epoch and writes persistent
checkpoints and a training history with validation F1. The historical evaluation code lives
in `evaluation.py` for future use.

### What we changed

- Added the IRENE graph constructor and graph losses to LookAroundNet (see the report, Section III-C).
- Fixed a shape error in the InfoNCE term of the IRENE loss that blocked training.
- Split preprocessing (CPU) from training (GPU), with a reusable cache and resumable checkpoints.

The LookAroundNet architecture, IRENE graph constructor, montage, filtering, resampling, labels,
window sizes and overlap, patient-balanced sampling, validation protocol, optimizer update order,
loss coefficients, learning rates and the **0.85 threshold** retain the original settings. The code
defaults are 512 examples per batch and 200 epochs; our reported run used **256 examples per batch**
(to fit on one 40 GB GPU) and **150 epochs** (`--batch-size 256 --epochs 150`).

### Commands

Run the commands from the repository root. Point `BIDS` at the dataset root containing
its subject directories and `participants.tsv`. When unset, the original default is
`data/tuh`. The splitter preserves the original EDF order and uses `train`, `dev/val`
and `eval/test` from the official table. Without a `split` column it uses the original
86/8/6 patient split and seed 42. Automatic splits must be nonempty and patient-disjoint.

`--train-glob` and `--val-glob` optionally replace individual splits. Quoted globs expand
inside the container. Supplying both without `BIDS` selects manual-only mode, with no
test membership to infer. With an automatic split, test membership is saved as recording
paths in `manifest.json` under `split_membership`. Only train and validation receive
cached arrays.

```bash
export BIDS=/ro/szcore/bids/tuh
export CACHE=/scratch/ml4science/lookaroundnet/cache
export CHECKPOINTS=/scratch/ml4science/lookaroundnet-modified/checkpoints
```

**Preprocess on CPU**

```bash
python lookaroundnet-modified/run.py --mode preprocess --device cpu --workers 32 --cache-dir "$CACHE"
```

**Run both stages in one process**

```bash
python lookaroundnet-modified/run.py --mode full --device cuda --workers 32 \
  --cache-dir "$CACHE" --checkpoint-dir "$CHECKPOINTS" \
  --loader-workers 4 --prefetch-factor 2 --max-runtime-hours 11.5
```

Full mode defaults to an 11.5-hour budget shared by preprocessing and training.
Preprocessing stops queuing work at the deadline and lets in-flight recordings finish.
Add `--resume` to read `last_checkpoint.pt` from the checkpoint directory, or supply an
explicit checkpoint path. Existing valid cache entries are reused in either case.

**Train on one GPU**

```bash
python lookaroundnet-modified/run.py --mode train --device cuda --epochs 150 --batch-size 256 \
  --cache-dir "$CACHE" --checkpoint-dir "$CHECKPOINTS" \
  --loader-workers 4 --prefetch-factor 2 --max-runtime-hours 11.5
```

**Resume**

```bash
python lookaroundnet-modified/run.py --mode train --device cuda \
  --cache-dir "$CACHE" --checkpoint-dir "$CHECKPOINTS" \
  --resume "$CHECKPOINTS/last_checkpoint.pt" \
  --loader-workers 4 --prefetch-factor 2 --max-runtime-hours 11.5
```

`--loader-workers 0` is the default and works with standard container shared memory.
`--no-pin-memory` and `--no-persistent-workers` allow testing each option independently.

### Cache and checkpoint lifecycle

- `--workers` overrides `WORKERS` and defaults to 32. The CLI sets `OMP_NUM_THREADS`,
  `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 1 before importing numerical libraries
  when it will spawn workers. Each preprocessing worker uses the existing MNE pipeline
  for one recording at a time.
- Each recording generation has separate uncompressed `eeg.npy` and `targets.npy` arrays
  and a `record.json`. The record preserves the range indices, original identifier,
  patient, sampling rate, filter and montage settings, and library versions. A complete
  `manifest.json` references immutable train and validation manifests. A failed
  attempt writes `preprocess_report.json`, exits nonzero and only reuses valid records
  on the next run. Existing completed manifests remain readable.
- Cache keys include preprocessing configuration, EDF and TSV resolved paths, file sizes
  and modification times, and the TSV SHA-256. Use `--verify-cache` to read and hash all
  cached array contents. The default reads the array headers, checks file sizes, and
  verifies payload checksums when modification times differ. If an EDF's contents
  change without changing its size or timestamp, use `--force-recompute`. Force and
  repairs publish new immutable generations. Older generations consume scratch space
  while they are retained. Original LookAroundNet may reuse these arrays only after
  checking its preprocessing fingerprint and handling its own precision policy.
- Training memory-maps the train and validation recordings in a small process-local
  mapping cache. Its job only needs the scratch mount. Rerun preprocessing with the
  two globs to republish an earlier three-split cache. Valid train and validation
  recordings are reused, and the new manifest excludes test records. A checkpoint
  from that earlier layout can resume if the train and validation fingerprints match.
- `best_model.pt` tracks the highest validation F1, retaining the earlier epoch on ties.
  `last_checkpoint.pt` stores model and IRENE weights, the bilinear scorer and critic,
  both optimizer states, the completed epoch, best-model selection, history, all RNG
  states for the active device, AMP scaler, config and cache identity. Schedule-Free
  weights and optimizer state are saved together after `optimizer.eval()`. At the next
  epoch, `optimizer.train()` restores the training view as it would in a continuous run.
  `training_history.json` exposes per-epoch training loss, training F1, validation F1 and
  timing. Resume can rebuild it from the last checkpoint.
- The runtime budget checks before batches and before starting an estimated epoch.
  An interruption can discard the in-progress epoch. Resume restarts from the first
  unfinished epoch using the saved RNG states. An initial checkpoint allows resuming
  even before epoch one completes. A single in-flight batch or checkpoint write can run
  past the budget check. The example leaves 30 minutes before the stated 12-hour limit.
- `--amp` opts into CUDA BF16 on GPUs with native support, or FP16 with gradient scaling.
  Use `--amp fp16` or `--amp bf16` to choose explicitly. Autocast is limited to the
  convolutions and temporal Transformer. The graph, attention across channels, both
  critic computations, classification loss and validation remain FP32.
  FP16 scales both optimizer steps and updates the scaler once per batch. AMP is off
  by default and should be benchmarked and checked on the assigned GPU before use.
  Library versions, hardware, CUDA kernels, explicit batch changes and AMP can affect
  numerical reproducibility. The loader uses a dedicated RNG for starting workers,
  so those startup draws no longer advance the RNG used by the model. Resume verifies
  the cache identity, training settings, device type and AMP mode.
  [PyTorch AMP guidance](https://pytorch.org/docs/stable/notes/amp_examples.html)

### Docker

Build the image from this directory. Set the UID/GID build arguments to values that can
access your local data and output directories (`1000` is a common Linux default):

```bash
docker build -f Dockerfile.modified \
  --build-arg LDAP_USERNAME=app \
  --build-arg LDAP_UID=1000 \
  --build-arg LDAP_GROUPNAME=app \
  --build-arg LDAP_GID=1000 \
  -t lookaroundnet-modified .

docker run --rm lookaroundnet-modified --help
```

To preprocess and train, mount the BIDS dataset read-only and a writable directory for
the cache and checkpoints. Replace the host paths with your own. GPU access requires a
Docker installation configured for NVIDIA GPUs.

```bash
docker run --rm --gpus all \
  -e BIDS=/data \
  -v /path/to/bids:/data:ro \
  -v /path/to/work:/work \
  lookaroundnet-modified \
  --mode full --device cuda --workers 8 \
  --cache-dir /work/cache --checkpoint-dir /work/checkpoints
```

For CPU-only preprocessing, omit `--gpus all` and use `--mode preprocess --device cpu`.

## Citation

If you use this code in your work, please cite the following preprint:

### BibTeX

```bibtex
@misc{sverrisson2026lookaroundnet,
  title        = {LookAroundNet: Extending Temporal Context with Transformers for Clinically Viable EEG Seizure Detection},
  author       = {Sverrisson, Þór and Guðmundsson, Steinn},
  year         = {2026},
  eprint       = {2601.06016},
  archivePrefix= {arXiv},
  primaryClass = {cs.LG},
  url          = {https://arxiv.org/abs/2601.06016}
}


@misc{li2026irene,
  title        = {Optimizing EEG Graph Structure for Seizure Detection: An Information Bottleneck and Self-Supervised Learning Approach},
  author       = {Li, Lincan and Kotoge, Rikuto and Piao, Xihao and Chen, Zheng and Dong, Yushun},
  year         = {2026},
  eprint       = {2604.01595},
  archivePrefix= {arXiv}
}
```
