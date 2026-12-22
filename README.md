# ECG classification on PTB-XL

Multi-label classification of 12-lead ECGs into five diagnostic groups, using the open
[PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) dataset.

> **Not a clinical tool.** This is a learning and research project. Do not use it for
> diagnosis or any medical decision. It uses public data only.

**Status:** work in progress. Both models are trained and compared on the validation fold. The test fold has not been evaluated.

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
python -m ecg.quality    # report failed heartbeat detection and heart rates
python -m ecg.train      # train the CNN with 3 seeds (about 20 minutes on a laptop CPU)
python -m ecg.compare    # compare the CNN with the baseline on fold 9
python -m ecg.final_eval # dry run of the final evaluation on fold 9 (needs the frozen models)
pytest
```

Tests that need the real dataset are skipped if it has not been downloaded.

### Training on a GPU (optional)

Everything runs on a CPU. For an NVIDIA GTX 1080 (Pascal), install the CUDA 12.6 build of
PyTorch first; newer CUDA builds do not support this card:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import torch; x = torch.ones(2, 2, device='cuda'); print((x @ x).sum().item())"
python -m ecg.train --device cuda
```

The third command runs a real CUDA operation, which `torch.cuda.is_available()` does not.
These GPU steps have not been tested yet.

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

Baseline on 99 handcrafted features. Gradient boosting was chosen over logistic regression
on fold 9, and only gradient boosting will be evaluated on the test fold. Brackets are 95% bootstrap intervals, resampling
whole patients.

| Class | Gradient boosting AUROC | Gradient boosting AP | Logistic regression AUROC | Logistic regression AP | Prevalence |
|---|---|---|---|---|---|
| NORM | 0.917 (0.904-0.928) | 0.892 (0.872-0.909) | 0.907 (0.894-0.919) | 0.876 (0.853-0.895) | 0.445 |
| MI | 0.866 (0.849-0.884) | 0.716 (0.678-0.755) | 0.847 (0.828-0.865) | 0.632 (0.584-0.681) | 0.252 |
| STTC | 0.874 (0.857-0.890) | 0.678 (0.632-0.723) | 0.855 (0.836-0.873) | 0.642 (0.593-0.689) | 0.246 |
| CD | 0.878 (0.856-0.898) | 0.790 (0.754-0.823) | 0.872 (0.850-0.892) | 0.759 (0.715-0.800) | 0.231 |
| HYP | 0.902 (0.881-0.921) | 0.657 (0.597-0.713) | 0.881 (0.858-0.903) | 0.595 (0.530-0.663) | 0.125 |
| **Macro** | **0.887** (0.879-0.895) | **0.747** (0.727-0.766) | 0.872 (0.863-0.881) | 0.701 (0.681-0.723) | 0.260 |

AP is average precision, which summarises the precision-recall curve; a random model would
score the prevalence. Gradient boosting is ahead by 0.015 macro AUROC (0.010 to 0.021) and
0.046 macro AP (0.032 to 0.059).

![Precision-recall curves of the gradient boosting baseline on fold 9](reports/baseline_val_pr.png)

### CNN compared with gradient boosting

A residual 1D CNN with about 479,000 parameters, trained on the raw signals. CNN values are
the mean ± standard deviation over 3 seeds (not an ensemble). The difference is CNN minus
gradient boosting on the same patient resamples, with a 95% interval. Fold 9 also chose
when each CNN stopped training, so these scores are somewhat optimistic.

| Class | CNN AUROC | Difference | CNN AP | Difference |
|---|---|---|---|---|
| NORM | 0.946 ± 0.002 | +0.030 (0.022 to 0.038) | 0.929 ± 0.002 | +0.037 (0.025 to 0.050) |
| MI | 0.919 ± 0.003 | +0.052 (0.039 to 0.065) | 0.819 ± 0.004 | +0.104 (0.077 to 0.130) |
| STTC | 0.931 ± 0.003 | +0.057 (0.045 to 0.070) | 0.792 ± 0.004 | +0.114 (0.080 to 0.148) |
| CD | 0.929 ± 0.002 | +0.051 (0.035 to 0.067) | 0.854 ± 0.004 | +0.063 (0.044 to 0.083) |
| HYP | 0.904 ± 0.003 | +0.002 (-0.010 to 0.014) | 0.654 ± 0.008 | -0.003 (-0.035 to 0.029) |
| **Macro** | **0.926** ± 0.001 | +0.038 (0.032 to 0.045) | **0.810** ± 0.002 | +0.063 (0.050 to 0.076) |

![Precision-recall curves of the CNN on fold 9](reports/cnn_val_pr.png)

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
