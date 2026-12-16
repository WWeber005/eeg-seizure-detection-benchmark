# EEG seizure detection

This project compares CatBoost, LookAroundNet and a modified LookAroundNet pipeline for EEG seizure detection. See the model directories for setup and usage. The evaluation scripts are in `evaluation/`.

The scripts require separately obtained EEG datasets and local paths. Running inference with the project-trained models also requires checkpoints supplied or trained separately.

## Third-party components

The bundled CatBoost implementation and authors’ pretrained models are from Zabihi et al., *A transparent AI assurance and benchmarking framework for EEG seizure detection on TUSZ seeded with a reproducible gradient-boosting ensemble*. Copyright 2026 The General Hospital Corporation. They are distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the [paper](https://doi.org/10.1038/s41598-026-41358-w) and the bundled README and license. This project adapts the code for its evaluation pipeline. The authors’ model binaries are in `models.zip` in the bundled CatBoost directory.

The LookAroundNet code and the modified variant retain their bundled Apache 2.0 license and citation. The project team trained its own checkpoints for the original LookAroundNet architecture in `lookaroundnet-main/`. Those checkpoints contain recording identifiers and are excluded from this release.
