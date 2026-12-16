# LookAroundNet

This repository contains the code implementation of [LookAroundNet](https://arxiv.org/abs/2601.06016).

## LookAroundNet-modified on EPFL RCP

The CPU job reads BIDS EDF/TSV pairs and publishes a recording cache on scratch. The GPU job
reads the cached train and validation splits, validates each epoch and writes persistent
checkpoints and a training history with validation F1. The historical evaluation code lives
in `evaluation.py` for future use.

### Audit and scientific behavior

| Confirmed in the previous implementation | Change |
| --- | --- |
| The GPU job ran EDF preprocessing before training. Each split used a separate 16-process pool and fetched results in submission order. All EEG arrays crossed into the parent process and remained resident. | CPU-only jobs use one configurable process pool for all splits. At most twice the worker count is in flight. Workers write their arrays and return metadata as they finish. |
| The iterable loader ran in the training process. Replicating the iterable across workers would repeat whole sampled epochs. Validation visited every sample index when selecting window starts. | One main-process sampler generates the existing balanced list each epoch. Workers fetch only assigned windows. Validation calculate aligned starts from segment ranges and sort once. |
| EEG was batched in its preprocessing dtype before being converted for the model. Metrics requested host scalars and lists in every training and validation batch. | Workers send FP32 windows, the dtype already used by the model. The cache retains the original dtype. CUDA transfer uses pinned memory and nonblocking copies by default. The loop transfers classification probabilities and mean loss at epoch boundaries. |
| The best model weights alone could not resume Schedule-Free training. Split validation checked files and allowed the same patient under different recordings. | Last checkpoints save all training state. CPU preprocessing rejects recordings or BIDS patient identifiers that appear in multiple splits. |

Profiling is needed to find how much time the RCP workload spends on filtering and resampling,
PVC traffic, page faults, window collation, GPU transfers, temporal attention, graph computation,
the critic and checkpoint writes. Worker count can be limited by storage bandwidth and system RAM.
The batch size also determines shared memory, pinned memory and GPU activation requirements.

The LookAroundNet architecture, IRENE graph constructor, montage, filtering, resampling, labels,
window sizes and overlap, patient-balanced sampling, validation protocol, optimizer update order,
loss coefficients, learning rates, **512 examples per batch**, **200 epochs** and **0.85 threshold**
retain the local baseline settings.

The existing loss contains a shape error that blocks training.

- The previous `IRENE_Loss` tried to overwrite the central-patch InfoNCE loss by passing
  `B × T` adjacency matrices to a bilinear scorer with `B` labels. The duplicate failed at
  training time. The pipeline uses the existing central slice `A[:, 85:128]` and its one-label
  calculation. The Donsker–Varadhan estimators, critic updates and loss weights are preserved.
  The graph loss still uses an exponential of critic scores, which can overflow for large scores.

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
export BIDS=/ro/szcore/bids/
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
python lookaroundnet-modified/run.py --mode train --device cuda \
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

The dedicated AMD64 image installs PyTorch 2.11 with the CUDA 12.6 runtime and uses
the same LDAP build arguments as the repository Dockerfile. Get these values from the
EPFL LDAP configuration. The image copies only the model code and license and runs as
the LDAP UID/GID. CUDA 12.6 GA pairs with Linux driver 560.28.03 or newer. NVIDIA also
documents limited CUDA 12.x minor-version compatibility on older 525-series or later
drivers. Confirm the actual RCP node with `nvidia-smi` and a CUDA smoke test.
[PyTorch AMD64 wheels](https://download.pytorch.org/whl/cu126/torch/) ·
[NVIDIA CUDA 12.6 release notes](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-toolkit-release-notes/index.html)

```bash
export IMAGE=registry.example.org/project/esl-seizure:v5

docker buildx build --platform linux/amd64 --load \
  --file lookaroundnet-modified/Dockerfile.modified \
  --build-arg LDAP_USERNAME="${LDAP_USERNAME:?set LDAP_USERNAME}" \
  --build-arg LDAP_UID="${LDAP_UID:?set LDAP_UID}" \
  --build-arg LDAP_GROUPNAME="${LDAP_GROUPNAME:?set LDAP_GROUPNAME}" \
  --build-arg LDAP_GID="${LDAP_GID:?set LDAP_GID}" \
  --tag "$IMAGE" lookaroundnet-modified

docker run --rm --platform linux/amd64 "$IMAGE" --help
docker run --rm --platform linux/amd64 --entrypoint python "$IMAGE" \
  -c 'import os, mne, numpy, pandas, schedulefree, scipy, sklearn, torch; assert os.getuid() != 0; assert torch.rand(2).device.type == "cpu"; print(torch.__version__, torch.version.cuda)'

docker push "$IMAGE"
```

### Run:ai

The flags below match the installed Run:ai CLI 2.26.75 `runai training submit --help`.
Use the read-only shared PVC as provided by RCP. The installed CLI documents only
`claimname` and `path` for `--existing-pvc`. The GPU job mounts scratch only.
The 32-core and 312 GB CPU settings are requested allocations, subject to admission and
project quota. The 8 CPU cores and 32–64 GB for GPU training are starting requests.
The project policy and NVIDIA driver available to this course allocation were not
queried. [Run:ai CLI reference](https://run-ai-docs.nvidia.com/self-hosted/reference/cli/runai/runai_training_standard_submit) ·
[EPFL RCP service description](https://www.epfl.ch/research/facilities/rcp/rcp-cluster---service-description/)

**Single job for preprocessing and training**

```bash
runai training submit lookaround-full --project course-cs-433-wweber \
  --image "$IMAGE" --image-pull-policy Always \
  --image-pull-my-credentials type=dockerRegistry,name=epfl-registry \
  --gpu-devices-request 1 --cpu-core-request 32 --cpu-core-limit 32 \
  --cpu-memory-request 312G --cpu-memory-limit 312G --large-shm \
  --environment-variable "BIDS=$BIDS" \
  --existing-pvc claimname=course-cs-433-shared-ro,path=/ro \
  --existing-pvc claimname=course-cs-433-scratch-g03,path=/scratch \
  --user-group-source fromTheImage --run-as-non-root \
  --command -- python run.py --mode full --device cuda --workers 32 \
  --cache-dir "$CACHE" --checkpoint-dir "$CHECKPOINTS" \
  --loader-workers 4 --prefetch-factor 2 --max-runtime-hours 11.5
```

To resume, use a new job name and append `--resume` to the Python arguments. Run:ai
reserves the GPU for the entire job, including the CPU preprocessing stage.

**CPU preprocessing job**

```bash
runai training submit lookaround-preprocess --project course-cs-433-wweber \
  --image "$IMAGE" --image-pull-policy Always \
  --image-pull-my-credentials type=dockerRegistry,name=epfl-registry \
  --cpu-core-request 32 --cpu-core-limit 32 \
  --cpu-memory-request 312G --cpu-memory-limit 312G \
  --environment-variable "BIDS=$BIDS" \
  --existing-pvc claimname=course-cs-433-shared-ro,path=/ro \
  --existing-pvc claimname=course-cs-433-scratch-g03,path=/scratch \
  --user-group-source fromTheImage --run-as-non-root \
  --command -- python run.py --mode preprocess --device cpu --workers 32 \
  --cache-dir "$CACHE"
```

**GPU training job**

```bash
runai training submit lookaround-train --project course-cs-433-wweber \
  --image "$IMAGE" --image-pull-policy Always \
  --image-pull-my-credentials type=dockerRegistry,name=epfl-registry \
  --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 8 \
  --cpu-memory-request 32G --cpu-memory-limit 64G --large-shm \
  --existing-pvc claimname=course-cs-433-scratch-g03,path=/scratch \
  --user-group-source fromTheImage --run-as-non-root \
  --command -- python run.py --mode train --device cuda \
  --cache-dir "$CACHE" --checkpoint-dir "$CHECKPOINTS" \
  --loader-workers 4 --prefetch-factor 2 --max-runtime-hours 11.5
```

For a continuation job use an available job name and append
`--resume "$CHECKPOINTS/last_checkpoint.pt"` to the Python arguments.

### Reproduce the tests and benchmark on RCP

```bash
python -m unittest discover -s lookaroundnet-modified/tests -v

for workers in 1 8 16 24 32; do
  /usr/bin/time -v python lookaroundnet-modified/run.py --mode preprocess --device cpu \
    --cache-dir "${CACHE}-benchmark-${workers}" --workers "$workers"
done

for workers in 0 2 4 8; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    PYTHONPATH=lookaroundnet-modified /usr/bin/time -v python -c '
import sys
from pathlib import Path
from cache import load_cached_splits
from run import default_config
from training import benchmark_loader, select_device

if __name__ == "__main__":
    config = default_config()
    data, _ = load_cached_splits(Path(sys.argv[1]), config, ("train",))
    options = {"workers": int(sys.argv[2]), "pin_memory": True}
    benchmark_loader(data["train"], config, select_device("cuda"), options, 100)
' "$CACHE" "$workers"
done

python lookaroundnet-modified/run.py --mode train --device cuda \
  --cache-dir "$CACHE" --checkpoint-dir "${CHECKPOINTS}-benchmark" \
  --loader-workers 4 --prefetch-factor 2 --epochs 1 --max-runtime-hours 11.5
```

Use distinct empty benchmark caches for fresh preprocessing measurements. A larger corpus is
needed to separate steady-state throughput from worker startup. CPU-stage logs include
recordings per minute, worker CPU time and peak RSS of the parent and largest worker. Use the
pod's cgroup memory and CPU metrics for aggregate usage. The loader logs cache validation time,
batch rate and startup cost. The training run logs peak allocated and reserved CUDA memory,
batches per second and train and validation times. Sample GPU utilization in the pod with
`nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 1`.

At about 60,000 windows per epoch and batch size 512 there are about 118 training batches per
epoch. Completing 200 epochs in 11.5 hours requires at most **207 seconds per epoch** including
validation and checkpoints, or under **1.75 seconds per batch** before the other costs.
The input batch alone is 360 MiB in FP32 and the 384-wide temporal feed-forward intermediate
is about 2.8 GiB. A single GPU's VRAM fit requires a real forward and backward run.
A higher-memory GPU preserves the batch and objective. Optional AMP needs a reproducibility
check. Reducing the batch size changes the pool of negative samples and the number of optimizer
updates. Gradient accumulation across smaller lots would also need an explicit design for
the critic and information terms to reproduce full-batch behavior.

### Local validation results

The CPU suite covers preprocessing equivalence, cache repair and patient split checks,
validation order, seeded sampling with persistent workers, FP32 optimizer updates and
epoch-exact resumption. The following historical loader measurements used only training
windows on macOS ARM64 with 10 logical CPUs and PyTorch 2.11.0.

The loader timings used 32 CPU batches of 8 windows with the production window
shape. Reading and validating the 12 training recording headers took 0.01–0.02 seconds.
The throughput after the first batch includes prefetched batches.

| Loader workers | Batches/s including startup | Batches/s after first batch |
| ---: | ---: | ---: |
| 0 | 271.54 | 337.68 |
| 2 | 32.78 | 468.47 |
| 4 | 31.15 | 636.13 |
| 8 | 22.33 | 667.27 |

These timings include small fixtures and local storage. CUDA, AMP, the Docker build,
GPU VRAM at batch size 512 and throughput on the full RCP corpus remain unverified.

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
