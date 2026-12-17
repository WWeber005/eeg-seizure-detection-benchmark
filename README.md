# Benchmarking EEG seizure detectors trained on TUSZ on an independent clinical dataset

**EPFL CS-433 Machine Learning — Project 2 (ML4Science)**, with the Embedded Systems Laboratory (ESL), EPFL.

**Team:** `Wiliam Weber`, `Lucas Brunschwick`, `Esther Deriaz` · **Report:** `Do EEG Seizure Detectors Trained on TUSZ Generalize?
Reproducing Two Recent Models and Testing Them on a Private Clinical Dataset` (PDF submitted separately)

We compare four EEG seizure detectors trained on TUSZ and evaluate them with the
official [SzCORE](https://pypi.org/project/szcore-evaluation/) framework on Dianalund,
a private clinical dataset never seen during training. Methods and results are
described in the report.

| Name in the results      | Model                                                     | Trained by |
| ------------------------ | --------------------------------------------------------- | ---------- |
| `catboost_authors`       | CatBoost ensemble of Zabihi et al. (50 models)            | Authors    |
| `catboost_ours`          | Same ensemble and hyperparameters, retrained on TUSZ      | Us         |
| `lookaroundnet_original` | LookAroundNet                                             | Us         |
| `lookaroundnet_modified` | LookAroundNet + learned dynamic channel graph (IRENE)             | Us         |

## Repository structure

```
.
├── requirements.txt, dockerfile          # environment for CatBoost + LookAroundNet
├── run_esl.sh                            # CatBoost training on TUSZ
├── run_lookaround.sh                     # LookAroundNet (original) training on TUSZ
├── predict_dianalund_esl.sh              # CatBoost predictions on Dianalund
├── predict_dianalund_lookaround.sh       # LookAroundNet predictions on Dianalund
├── A-Transparent-AI-Assurance-...-TUSZ-main/   # CatBoost code and models of the authors
│   ├── convert_bids_to_tusz.py           # (ours) BIDS annotations -> authors' CSV format
│   ├── train_catboost.py                 # (ours) retraining with patient-wise CV
│   └── predict_catboost.py               # (ours) ensemble prediction
├── lookaroundnet-main/                   # original LookAroundNet
│   └── predict_lookaround.py             # (ours) prediction for both LookAroundNet versions
├── lookaroundnet-modified/               # our modified LookAroundNet (own README, tests, Dockerfile)
├── evaluation/evaluate_predictions.py    # thresholds, median filter, SzCORE scoring
└── models/                               # trained checkpoints
```

## Data

No EEG data is included.

- **TUSZ (training)**: free after registration with the
  [NEDC](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/). Our scripts read its
  **BIDS** version (`sub-*/ses-*/eeg/*_eeg.edf` + `*_events.tsv`, and a `participants.tsv`
  with the official train/dev/eval split), available on the EPFL RCP course volume.
- **Dianalund (evaluation)**: private ESL dataset in the same format, only on the RCP
  cluster (`/ro/szcore/bids/dianalund`). It cannot be redistributed.

## Installation

Python 3.12.

```bash
pip install -r requirements.txt               # training and prediction
pip install -r evaluation/requirements.txt    # evaluation (separate env, pinned SzCORE versions)
```

Extract the authors' CatBoost models once:

```bash
cd A-Transparent-AI-Assurance-and-Benchmarking-Framework-for-EEG-Seizure-Detection-on-TUSZ-main
unzip models.zip -d .
cp feature_cols_base.txt feature_cols_full.txt best_threshold.txt event_params.json models/
cd ..
```

All jobs were run on the EPFL RCP cluster with the Docker images `dockerfile`,
`evaluation/Dockerfile` and `lookaroundnet-modified/Dockerfile.modified` (built with
your LDAP `--build-arg`s). Run:ai commands are in `lookaroundnet-modified/README.md`.
Outside Docker, set first:

```bash
export ESL_DIR=$PWD/A-Transparent-AI-Assurance-and-Benchmarking-Framework-for-EEG-Seizure-Detection-on-TUSZ-main
export LOOKAROUND_DIR=$PWD/lookaroundnet-main
```

## Reproducing the results

**1. CatBoost on TUSZ** (CPU). Converts annotations, preprocesses, extracts features and
trains 50 models with 10-fold patient-wise CV. Finished steps are skipped on relaunch.

```bash
DATA=/path/to/workdir BIDS=/path/to/tusz_bids WORKERS=16 bash run_esl.sh
```

**2. Original LookAroundNet on TUSZ** (GPU). Keeps the epoch with the best validation F1.

```bash
BIDS=/path/to/tusz_bids OUT=/path/to/lookaround_results bash run_lookaround.sh
```

**3. Modified LookAroundNet on TUSZ** (CPU preprocessing, then GPU; add `--resume` to continue).

```bash
export BIDS=/path/to/tusz_bids CACHE=/path/to/cache CHECKPOINTS=/path/to/checkpoints
python lookaroundnet-modified/run.py --mode preprocess --device cpu --cache-dir "$CACHE"
python lookaroundnet-modified/run.py --mode train --device cuda \
    --cache-dir "$CACHE" --checkpoint-dir "$CHECKPOINTS" --loader-workers 4
```

**4. Predictions on Dianalund.** Checkpoint paths are written in the scripts
(`--models_dir` in `predict_dianalund_esl.sh`, `ORIGINAL` and `MODIFIED` in
`predict_dianalund_lookaround.sh`); edit them if your checkpoints are elsewhere.

```bash
BIDS=/ro/szcore/bids/dianalund OUT=/scratch/predictions_dianalund bash predict_dianalund_esl.sh
BIDS=/ro/szcore/bids/dianalund OUT=/scratch/predictions_dianalund NOTCH=50 bash predict_dianalund_lookaround.sh
```

**5. SzCORE evaluation.** Converts predictions to one probability per second, applies
each model's threshold (with and without an 11 s median filter) and scores with the
official evaluator. Results are in `szcore_results.csv`; the output folder must be new.

```bash
python evaluation/evaluate_predictions.py --bids /ro/szcore/bids/dianalund \
    --predictions /scratch/predictions_dianalund --output /scratch/evaluation_dianalund
```

| Model | Threshold | Origin |
| --- | --- | --- |
| `catboost_authors` | 0.44 | authors' `best_threshold.txt` |
| `catboost_ours` | 0.630 | `<TODO>` |
| `lookaroundnet_original`, `lookaroundnet_modified` | 0.85 | LookAroundNet default |

**Tests** (modified LookAroundNet): `python -m unittest discover -s lookaroundnet-modified/tests -v`

## Pretrained models

| Model | Where |
| --- | --- |
| CatBoost (authors) | The pretrained models are publicly available in the [authors' GitHub repository](https://github.com/Mzabihi/A-Transparent-AI-Assurance-and-Benchmarking-Framework-for-EEG-Seizure-Detection-on-TUSZ); a copy is included as `models.zip` in the authors' folder here |
| CatBoost (ours) | `models/catboost_ours/` — `<TODO>` |
| LookAroundNet original | not released (checkpoints contain recording identifiers); retrain with step 2 |
| LookAroundNet modified | `models/lookaroundnet-modified/` — `<TODO>` |

## Third-party code and references

- **CatBoost pipeline and models**: Zabihi M. et al., *A transparent AI assurance and benchmarking
  framework for EEG seizure detection on TUSZ seeded with a reproducible gradient-boosting ensemble*,
  Sci. Rep. 16, 11283 (2026), [doi:10.1038/s41598-026-41358-w](https://doi.org/10.1038/s41598-026-41358-w).
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- **LookAroundNet**: Sverrisson Þ., Guðmundsson S., arXiv:2601.06016 (2026). Apache 2.0.
- **SzCORE**: Dan J. et al., Epilepsia (2025); packages `szcore-evaluation`, `timescoring`, `epilepsy2bids`.
- **TUSZ**: Shah V. et al., Frontiers in Neuroinformatics 12:83 (2018).

**External libraries** (versions in `requirements.txt`, `evaluation/requirements.txt` and `lookaroundnet-modified/Dockerfile.modified`):

| Library | Used for |
| --- | --- |
| [PyTorch](https://pytorch.org) | LookAroundNet models and training |
| [schedulefree](https://github.com/facebookresearch/schedule_free) | Schedule-free AdamW optimizer |
| [CatBoost](https://catboost.ai) | Gradient-boosting ensemble |
| [MNE-Python](https://mne.tools) | EDF reading, filtering, resampling |
| [pyEDFlib](https://github.com/holgern/pyedflib) | EDF duration check in the evaluation |
| [PyWavelets](https://pywavelets.readthedocs.io) | Wavelet features (CatBoost pipeline) |
| [scikit-learn](https://scikit-learn.org) | Metrics (F1, AUROC) |
| [NumPy](https://numpy.org), [SciPy](https://scipy.org), [pandas](https://pandas.pydata.org) | Arrays, signal processing, tables |
| [PyArrow](https://arrow.apache.org/docs/python/) | Parquet feature files |
| [joblib](https://joblib.readthedocs.io), [tqdm](https://tqdm.github.io) | Parallelism, progress bars |
| [szcore-evaluation](https://pypi.org/project/szcore-evaluation/), [timescoring](https://pypi.org/project/timescoring/), [epilepsy2bids](https://pypi.org/project/epilepsy2bids/) | Official SzCORE scoring and BIDS annotations |

Research code only, not for clinical use.
