# Beyond TUSZ: External Evaluation of EEG Seizure Detectors

*Reproducing CatBoost and LookAroundNet and Testing Them on a Private Long-Term EEG Dataset*

**EPFL CS-433 Machine Learning — Project 2 (ML4Science), Group 03**, hosted by the Embedded Systems Laboratory (ESL), EPFL.

**Team:** William Weber, Esther Deriaz, Lucas Brunschwick (report submitted separately as PDF)

We compare four EEG seizure detectors trained on TUSZ and evaluate them with the
official [SzCORE](https://pypi.org/project/szcore-evaluation/) framework on Dianalund,
a private clinical dataset never seen during training. Methods and results are
described in the report.

| Name in the results      | Model                                                     | Trained by |
| ------------------------ | --------------------------------------------------------- | ---------- |
| `catboost_authors`       | CatBoost of Zabihi et al.: 3 averaged ensembles (base, full, sens), 50 models | Authors (pretrained, used as released) |
| `catboost_ours`          | Same ensembles and hyperparameters, retrained by us on the BIDS version of TUSZ | Us |
| `lookaroundnet_original` | LookAroundNet | Us |
| `lookaroundnet_modified` | LookAroundNet + learned graph constructor of IRENE | Us |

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
├── lookaroundnet-modified/               # our modified LookAroundNet (own README, Dockerfile)
├── evaluation/evaluate_predictions.py    # thresholds, median filter, SzCORE scoring
└── models/catboost_ours/tune_threshold_simple.py   # selection of the new CatBoost threshold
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
your LDAP `--build-arg`s). Outside Docker, set first:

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

**1b. New CatBoost threshold.** Selects the threshold that maximizes window-level F1 on
the out-of-fold TUSZ predictions written by step 1 (`predictions.csv`), using the
precision–recall curve of scikit-learn. Run it from the folder that contains `predictions.csv`:

```bash
cd /path/to/workdir/models_ours
python /path/to/repo/models/catboost_ours/tune_threshold_simple.py   # prints threshold 0.63, F1, AUROC
```

**2. Original LookAroundNet on TUSZ** (GPU). 150 epochs (our compute budget); keeps the
epoch with the best validation F1. Batch size 512, processed as two accumulated
half-batches of 256 to fit on one 40 GB GPU.

```bash
BIDS=/path/to/tusz_bids OUT=/path/to/lookaround_results EPOCHS=150 ACCUM_STEPS=2 bash run_lookaround.sh
```
**3. Modified LookAroundNet on TUSZ** (CPU preprocessing, then GPU; add `--resume` to continue).
Batch size 256 instead of 512, so that the model fits on one 40 GB GPU, and 150 epochs.

```bash
export BIDS=/path/to/tusz_bids CACHE=/path/to/cache CHECKPOINTS=/path/to/checkpoints
python lookaroundnet-modified/run.py --mode preprocess --device cpu --cache-dir "$CACHE"
python lookaroundnet-modified/run.py --mode train --device cuda --epochs 150 --batch-size 256 \
    --cache-dir "$CACHE" --checkpoint-dir "$CHECKPOINTS" --loader-workers 4
```

**4. Predictions on Dianalund.** Checkpoint paths are written in the scripts
(`--models_dir` in `predict_dianalund_esl.sh`, `ORIGINAL` and `MODIFIED` in
`predict_dianalund_lookaround.sh`); edit them to point to your checkpoints, for
example `models/catboost_ours` for the retrained CatBoost and
`$CHECKPOINTS/best_model.pt` for the modified LookAroundNet.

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
| `catboost_ours` | 0.630 | maximizes window F1 on out-of-fold TUSZ predictions (step 1b) |
| `lookaroundnet_original`, `lookaroundnet_modified` | 0.85 | LookAroundNet default |


## Pretrained Models

| Model | Availability |
| --- | --- |
| CatBoost (authors) | Publicly available in the [authors' GitHub repository](https://github.com/Mzabihi/A-Transparent-AI-Assurance-and-Benchmarking-Framework-for-EEG-Seizure-Detection-on-TUSZ). A copy is included as `models.zip` in the authors' folder. |
| CatBoost (ours) | The pretrained models are available in `models/catboost_ours/`. |
| LookAroundNet (original) | Not publicly released. Retrain using Step 2. |
| LookAroundNet (modified) | Not publicly released. Retrain with step 3  |

### LookAroundNet Checkpoint Availability

The original LookAroundNet checkpoints are not publicly released because they contain dataset-specific metadata from the Temple University Hospital EEG Seizure Corpus (TUSZ), including pseudonymized patient identifiers, recording identifiers, and dataset split information.

To protect patient privacy and prevent unauthorized disclosure of dataset-specific information, these checkpoints are excluded from this repository.

To support reproducibility, we provide the model architecture, training pipeline, hyperparameters, and evaluation code. Researchers with authorized access to TUSZ can independently reproduce the trained models by following the instructions in Step 2. The modified LookAroundNet checkpoints are also not publicly released. To reproduce the modified model, follow Step 3.


## Third-party code and references

- **CatBoost pipeline and models**: Zabihi M. et al., *A transparent AI assurance and benchmarking
  framework for EEG seizure detection on TUSZ seeded with a reproducible gradient-boosting ensemble*,
  Sci. Rep. 16, 11283 (2026), [doi:10.1038/s41598-026-41358-w](https://doi.org/10.1038/s41598-026-41358-w).
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- **LookAroundNet**: Sverrisson Þ., Guðmundsson S., arXiv:2601.06016 (2026). Apache 2.0.
- **IRENE** (graph constructor and graph losses of `lookaroundnet-modified/`): Li L., Kotoge R.,
  Piao X., Chen Z., Dong Y., *Optimizing EEG graph structure for seizure detection: an information
  bottleneck and self-supervised learning approach*, arXiv:2604.01595 (2026).
- **SzCORE**: Dan J. et al., *SzCORE: Seizure community open-source research evaluation framework
  for the validation of electroencephalography-based automated seizure detection algorithms*,
  Epilepsia 66, 14–24 (2025); packages `szcore-evaluation`, `timescoring`, `epilepsy2bids`.
- **SzCORE challenge and Dianalund**: Dan J., Shahbazinia A., Kechris C., Atienza D., *Quantifying the
  generalization gap in seizure detection: a large-scale empirical benchmark via the SzCORE challenge*,
  ICML 2026, PMLR 306.
- **CatBoost**: Prokhorenkova L. et al., *CatBoost: unbiased boosting with categorical features*, NeurIPS 2018.
- **TUSZ**: Shah V. et al., Frontiers in Neuroinformatics 12:83 (2018).
- **Modified third-party files:** `preprocess_TUHEEGSeizure.py` (added a `--workers` option for parallel preprocessing) and `lookaroundnet-main/run.py` (settings read from
  the `BIDS`, `OUT`, `EPOCHS` and `ACCUM_STEPS` environment variables, and gradient accumulation). All other files in the authors' folders are unchanged, except the new
  files marked (ours).

**External libraries** :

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
