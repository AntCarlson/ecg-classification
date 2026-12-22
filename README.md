# ECG classification on PTB-XL

Multi-label classification of 12-lead ECGs into five diagnostic groups, using the open
[PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) dataset.

> **Not a clinical tool.** This is a learning and research project. Do not use it for
> diagnosis or any medical decision. It uses public data only.

**Status:** work in progress. Project setup is done; no models or results yet.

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
pytest
```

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
