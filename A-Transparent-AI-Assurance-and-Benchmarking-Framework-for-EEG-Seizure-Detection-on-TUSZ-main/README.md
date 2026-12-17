# Transparent AI Assurance & Benchmarking Framework for EEG Seizure Detection (Inference Pipeline)

This repository contains the inference-time pipeline used in the publication:

**"A Transparent AI Assurance and Benchmarking Framework for EEG Seizure Detection on TUSZ Seeded with a Reproducible Gradient-Boosting Ensemble"**

## Scope of this release

This repository provides pretrained models and code for offline inference only. It does not include model training, hyperparameter optimization, cross-validation, threshold selection, or full reproduction of the performance analyses reported in the accompanying paper.

The inference pipeline outputs window-level seizure probabilities and post-processed predicted seizure intervals using the frozen model ensemble, probability threshold, and event post-processing parameters reported in the paper.

Once a feature table has been generated, `infer.py` does not require ground-truth labels. The included raw-EDF preprocessing script currently expects a companion annotation CSV. These labels are used only for window labeling and optional evaluation outputs; they are not inputs to the pretrained classifier.

Any evaluation metrics generated when labels are available are provided only as optional convenience outputs and should not be interpreted as an exact reproduction of the paper’s event-level analysis, which used the original expert-annotated seizure onset and offset intervals.

## Intended use

This repository is provided for research use only. The software and pretrained models are not medical devices and are not intended for clinical diagnosis, real-time patient monitoring, or autonomous clinical decision-making.

## Run Order (Required)

1. `preprocess_TUHEEGSeizure.py` — preprocess EDF + annotation CSV into windowed `.npz`
2. `fxpipeline.py` — extract features from `.npz` into a tabular feature file (CSV/Parquet/etc.)
3. `infer.py` — run an ensemble of trained CatBoost models to produce window probabilities and predicted seizure events

A trained model bundle is provided as `models.zip` and must be unzipped prior to inference.

---

## Contents

* `preprocess_TUHEEGSeizure.py`
* `fxpipeline.py`
* `infer.py`
* `models.zip` *(included; unzip before running inference)*

### Recommended Directory Layout

```text
.
├── preprocess_TUHEEGSeizure.py
├── fxpipeline.py
├── infer.py
├── models.zip
├── data_raw/              # your EDF + CSV pairs
├── npz_windows/           # output of preprocess step
├── features/              # output of feature extraction step
├── models/             # created by unzipping models.zip
└── infer_results/         # output of inference step
```

---

## Data Requirements

### Input Files

For each recording, the pipeline expects:

* `xxx.edf` (EEG recording)
* `xxx.csv` (annotation file) **in the same folder**, same basename

**Example:**

```text
subjectA/session1/recording01.edf
subjectA/session1/recording01.csv
```

The annotation CSV must contain columns equivalent to:

* `start_time` (seconds)
* `stop_time` (seconds)
* `label` (string label)

---

## Environment Setup

Python 3.10+ recommended.

### Install Dependencies

```bash
pip install numpy pandas scipy mne pywavelets scikit-learn joblib catboost tqdm pyarrow
```

**Notes:**

* `mne` is required for EDF reading/resampling.
* `catboost` is required for `infer.py`.

---

## Step 0 — Unzip Trained Models (from Authors)

Unzip `models.zip` so it produces a model directory (default expected by `infer.py` is `models/`).

```bash
unzip models.zip -d .
```
This creates the models/ directory containing the trained CatBoost model files.

Before running inference, copy the following four files from the repository root into models/:

feature_cols_base.txt
feature_cols_full.txt
event_params.json
best_threshold.txt

After unzipping, you should have something like:

```text
models/
  cb_base_r1_fold01.cbm
  ...
  cb_full_r2_fold10.cbm
  cb_sens_r1_fold10.cbm
  feature_cols_base.txt
  feature_cols_full.txt
  event_params.json          
  best_threshold.txt         
```

If your folder name differs, you can point inference to it via `--models_dir`.
---

## Step 1 — Preprocess EDF + CSV → Windowed NPZ

This script:

* Resamples to **200 Hz**
* Applies fixed-order **bipolar montage** (zero-pads missing pairs; skips if too many missing)
* Filters: **60 Hz notch**, **0.5 Hz HP**, **35 Hz LP**
* Windows into **60 s** windows with **75% overlap** (15 s stride)
* Labels windows based on seizure overlap rule:
  * seizure window if overlap ≥ `min(theta_win*60, theta_seiz*seizure_len)`

### Run

```bash
python preprocess_TUHEEGSeizure.py data_raw/ npz_windows/
```

### Output

Creates one `.npz` per EDF (flattened relative path naming). Each `.npz` contains:

* `win60`: `(N, n_chan, L60)`
* `labels`: `(N,)`
* `win_start_sec`, `win_end_sec`
* `win_start_unix`, `win_end_unix` *(NaN if EDF lacks meas_date)*
* `chan_names`
* `sfreq`

---

## Step 2 — Feature Extraction (NPZ → Tabular Feature File)

Run feature extraction over a directory of `.npz` files:

```bash
python fxpipeline.py --root npz_windows/ --out features/features.parquet
```

### Parallelism Controls

```bash
python fxpipeline.py --root npz_windows/ --out features/features.parquet \
  --workers 8 --chunksize 2
```

### Output

A table with one row per 60 s window including metadata:

* `file_id`, `win_idx`, `start_sec`, `end_sec`, `label`
* engineered features (time-domain, Welch PSD, wavelets, PLV, coherence, temporal evolution, etc.)

---

## Step 3 — Inference / Testing (Features → Probabilities + Events)

Run inference using the trained ensemble:

```bash
python infer.py --mode infer \
  --infer_path features/features.parquet \
  --models_dir models \
  --splits 10 \
  --results_dir infer_results
```

### Outputs

#### Window-Level Outputs

* `infer_results/<input>_infer_windows.csv`
  
  Includes all feature rows plus `prob` (ensemble probability).

#### Event-Level Outputs

* If labels exist in the feature file (`label` column present):
  * `<input>_infer_event_summary.csv`
  * `<input>_infer_event_metrics_per_file.csv`
  * plus additional event artifacts written by the pipeline (e.g., predicted/GT intervals)

* If labels do **not** exist:
  * `<input>_infer_predicted_events.csv` *(predicted intervals only)*

### Inference Behavior (High Level)

* Loads three CatBoost ensembles and averages their probabilities:
  * CatBoost BASE (`cb_base_*`)
  * CatBoost FULL (`cb_full_*`)
  * CatBoost FULL (high-sensitivity) (`cb_sens_*`)
* Adds temporal context features internally: `add_temporal_context_features(k=7)`
* Uses `best_threshold.txt` if present; otherwise defaults to `0.44`
* Applies event post-processing (smoothing/dilation/merging/min durations), using `event_params.json` if present

---

## Citation

If you use this code (in whole or in part), please cite:

Zabihi, M., Gilmore, E.J., Ding, K. et al. A transparent AI assurance and benchmarking framework for EEG seizure detection on TUSZ seeded with a reproducible gradient-boosting ensemble. Sci Rep 16, 11283 (2026). https://doi.org/10.1038/s41598-026-41358-w


## Release and maintenance status

This repository is provided as a frozen inference release accompanying the associated publication. It is not actively maintained.

Issues, pull requests, feature requests, and technical support are not accepted. No future updates, bug fixes, compatibility updates, or maintenance are guaranteed. The software and pretrained models are provided as-is under the terms of the repository license.

---

## License

This repository is released under:

**Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**  
[https://creativecommons.org/licenses/by-nc/4.0/](https://creativecommons.org/licenses/by-nc/4.0/)

**Copyright (c) 2026 The General Hospital Corporation**  
All rights reserved.

**Attribution** — You must give appropriate credit, provide a link to the license, and indicate if changes were made. You may do so in any reasonable manner, but not in any way that suggests the licensor endorses you or your use.

**NonCommercial** — You may not use the material for commercial purposes.
