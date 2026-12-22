# ECG classification on PTB-XL

Multi-label classification of 12-lead ECGs into five diagnostic groups, using the open
[PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) dataset.

> **Not a clinical tool.** This is a learning and research project. Do not use it for
> diagnosis or any medical decision. It uses public data only.

**Status:** work in progress. The baseline is done; the CNN is next.

## Problem

Given a ten-second, 12-lead ECG, predict which of these groups apply. One recording can
belong to several.

| Label | Meaning |
|---|---|
| NORM | Normal ECG |
| MI | Myocardial infarction |
| STTC | ST/T change |
| CD | Conduction disturbance |
| HYP | Hypertrophy |

Two models will be compared on the same official patient-wise folds: a baseline using
handcrafted features, and a small 1D convolutional network.

## How to run

Requires Python 3.13.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .

python -m ecg.download   # metadata and 100 Hz recordings into data/ (about 0.6 GB)
python -m ecg.data       # build the cached arrays (about 1 GB) and print class counts
python -m ecg.baseline   # train the baseline and write validation results to reports/
pytest
```

Tests that need the real dataset are skipped if it has not been downloaded.

## Data

Records without any of the five labels are left out, which leaves 21,388 of 21,799.
The split uses PTB-XL's `strat_fold` column, so no patient appears in more than one split.

| Split | Folds | Records | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|---|
| Train | 1-8 | 17,084 | 7,596 | 4,379 | 4,186 | 3,907 | 2,119 |
| Validation | 9 | 2,146 | 955 | 540 | 528 | 495 | 268 |
| Test | 10 | 2,158 | 963 | 550 | 521 | 496 | 262 |

## Results so far

These are **validation** scores (fold 9), which were also used to choose the model, so they
are slightly optimistic. The test set (fold 10) will be evaluated once, after both models
are finished.

Baseline: gradient boosting on 98 handcrafted features.

| Class | AUROC | Average precision | Prevalence |
|---|---|---|---|
| NORM | 0.919 | 0.893 | 0.445 |
| MI | 0.863 | 0.706 | 0.252 |
| STTC | 0.877 | 0.679 | 0.246 |
| CD | 0.876 | 0.789 | 0.231 |
| HYP | 0.899 | 0.646 | 0.125 |
| **Macro** | **0.887** | **0.743** | 0.260 |

Average precision summarises the precision-recall curve; a random model would score the
prevalence.

![Precision-recall curves of the baseline on fold 9](reports/baseline_val_pr.png)

## Design decisions

See [DECISIONS.md](DECISIONS.md).

## Dataset and citation

PTB-XL is published on PhysioNet under the
[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) licence.

- Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I., Samek, W., &
  Schaeffter, T. (2020). PTB-XL, a large publicly available electrocardiography dataset.
  *Scientific Data*, 7, 154. <https://doi.org/10.1038/s41597-020-0495-6>
- Wagner, P., Strodthoff, N., Bousseljot, R., Samek, W., & Schaeffter, T. (2022). PTB-XL, a
  large publicly available electrocardiography dataset (version 1.0.3). *PhysioNet*.
  <https://doi.org/10.13026/kfzx-aw45>
- Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*,
  101(23), e215-e220.
