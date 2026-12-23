# ECG classification on PTB-XL

[![CI](https://github.com/AntCarlson/ecg-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/AntCarlson/ecg-classification/actions/workflows/ci.yml)

Multi-label classification of 10-second, 12-lead ECGs into five diagnostic groups, using the
open [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) dataset. A small 1D convolutional
network (CNN) on the raw signal is compared with gradient boosting (GBM) on handcrafted
features.

> **Not a clinical tool.** This is a learning and research project. Do not use it for
> diagnosis or any medical decision. It uses public data only.

**On the test set (fold 10, scored once), macro AUROC is 0.923 for the CNN and 0.873 for gradient
boosting: a difference of +0.050 (95% interval +0.042 to +0.058). Average precision: 0.816 and 0.728.**

## Results

The test set (fold 10) was **scored once**, under a
[protocol committed beforehand](DECISIONS.md#final-evaluation-on-fold-10-frozen-protocol)
([run log](reports/fold10/runs.log)). Fold 9 was used during development, so its scores are
shown beside the test scores, not combined with them.

Parentheses hold 95% bootstrap intervals that resample whole patients. CNN values are the mean
of 3 training seeds (not an ensemble). Differences are paired, on the same resamples.

| Macro metric | Model | **Fold 10 (test)** | Fold 9 (validation) |
|---|---|---|---|
| AUROC | CNN | **0.923 (0.915 to 0.930)** | 0.926 (0.919 to 0.932) |
| AUROC | Gradient boosting | **0.873 (0.863 to 0.883)** | 0.887 (0.879 to 0.895) |
| AUROC | CNN minus GBM | **+0.050 (+0.042 to +0.058)** | +0.038 (+0.032 to +0.045) |
| Average precision | CNN | **0.816 (0.800 to 0.831)** | 0.810 (0.792 to 0.826) |
| Average precision | Gradient boosting | **0.728 (0.709 to 0.748)** | 0.747 (0.727 to 0.766) |
| Average precision | CNN minus GBM | **+0.088 (+0.074 to +0.102)** | +0.063 (+0.050 to +0.076) |

The CNN is ahead of gradient boosting on both folds.

- **The HYP gain is small and uncertain.** There was none on fold 9. On fold 10 the AUROC
  interval reaches zero, and the AP interval only just excludes it.
- **AUROC gains for NORM, MI, STTC and CD cannot be ranked on fold 10**, where their intervals
  overlap. (On fold 9, the NORM interval lay below those of MI and STTC.)
- **The HYP AUROC gain is smaller than MI's and STTC's** on both folds: the intervals do not
  overlap.
- **AP gains are not comparable across classes**, because the classes differ in prevalence.
- **The drop in gradient boosting from fold 9 to fold 10 is unexplained.** It is consistent
  with sampling variation plus mild selection on fold 9, though borderline (about two
  standard errors).

### Per class: AUROC

| Class | Model | **Fold 10 (test)** | Fold 9 (validation) |
|---|---|---|---|
| NORM | CNN | **0.944 (0.935 to 0.953)** | 0.946 (0.938 to 0.954) |
| NORM | Gradient boosting | **0.898 (0.883 to 0.912)** | 0.917 (0.904 to 0.927) |
| NORM | CNN minus GBM | **+0.046 (+0.036 to +0.057)** | +0.030 (+0.022 to +0.038) |
| MI | CNN | **0.916 (0.904 to 0.927)** | 0.919 (0.907 to 0.931) |
| MI | Gradient boosting | **0.845 (0.824 to 0.865)** | 0.866 (0.849 to 0.884) |
| MI | CNN minus GBM | **+0.071 (+0.055 to +0.089)** | +0.052 (+0.039 to +0.066) |
| STTC | CNN | **0.934 (0.922 to 0.945)** | 0.931 (0.919 to 0.942) |
| STTC | Gradient boosting | **0.870 (0.852 to 0.888)** | 0.874 (0.857 to 0.890) |
| STTC | CNN minus GBM | **+0.064 (+0.049 to +0.079)** | +0.057 (+0.045 to +0.070) |
| CD | CNN | **0.915 (0.898 to 0.931)** | 0.929 (0.914 to 0.942) |
| CD | Gradient boosting | **0.863 (0.839 to 0.885)** | 0.878 (0.856 to 0.898) |
| CD | CNN minus GBM | **+0.052 (+0.036 to +0.068)** | +0.051 (+0.035 to +0.067) |
| HYP | CNN | **0.904 (0.883 to 0.922)** | 0.904 (0.884 to 0.922) |
| HYP | Gradient boosting | **0.889 (0.866 to 0.909)** | 0.902 (0.881 to 0.921) |
| HYP | CNN minus GBM | **+0.015 (-0.0003 to +0.030)** | +0.002 (-0.010 to +0.014) |

### Per class: average precision

Average precision (AP) summarises the precision-recall curve. A random model would score the
class's share of records, which on fold 10 is NORM 0.45, MI 0.25, STTC 0.24, CD 0.23 and
HYP 0.12.

| Class | Model | **Fold 10 (test)** | Fold 9 (validation) |
|---|---|---|---|
| NORM | CNN | **0.924 (0.909 to 0.937)** | 0.929 (0.915 to 0.941) |
| NORM | Gradient boosting | **0.868 (0.845 to 0.888)** | 0.892 (0.872 to 0.909) |
| NORM | CNN minus GBM | **+0.055 (+0.041 to +0.072)** | +0.037 (+0.025 to +0.050) |
| MI | CNN | **0.813 (0.781 to 0.839)** | 0.819 (0.791 to 0.847) |
| MI | Gradient boosting | **0.676 (0.631 to 0.719)** | 0.716 (0.678 to 0.755) |
| MI | CNN minus GBM | **+0.137 (+0.104 to +0.170)** | +0.104 (+0.077 to +0.130) |
| STTC | CNN | **0.832 (0.798 to 0.861)** | 0.792 (0.754 to 0.831) |
| STTC | Gradient boosting | **0.683 (0.639 to 0.727)** | 0.678 (0.632 to 0.723) |
| STTC | CNN minus GBM | **+0.148 (+0.115 to +0.183)** | +0.114 (+0.080 to +0.148) |
| CD | CNN | **0.836 (0.804 to 0.863)** | 0.854 (0.826 to 0.878) |
| CD | Gradient boosting | **0.772 (0.734 to 0.806)** | 0.790 (0.754 to 0.823) |
| CD | CNN minus GBM | **+0.064 (+0.044 to +0.084)** | +0.063 (+0.044 to +0.083) |
| HYP | CNN | **0.676 (0.620 to 0.725)** | 0.654 (0.596 to 0.712) |
| HYP | Gradient boosting | **0.641 (0.582 to 0.696)** | 0.657 (0.597 to 0.713) |
| HYP | CNN minus GBM | **+0.035 (+0.004 to +0.064)** | -0.003 (-0.035 to +0.029) |

The results tables are rounded from the 4-decimal CSV files in [reports/](reports/) and may differ
by 0.001 from figures in [DECISIONS.md](DECISIONS.md).

### Curves on fold 10

The CNN line is the mean curve of the 3 seeds, shaded from lowest to highest. The macro panel
averages the five class curves point by point, so its area can differ slightly from the
macro values above.

![ROC curves on fold 10, per class and macro](reports/fold10/run1/roc.png)

![Precision-recall curves on fold 10, per class and macro](reports/fold10/run1/precision_recall.png)

## Error analysis

For each model and class, the decision threshold with the best F1 **on fold 9** was fixed and
applied to fold 10. The fold-9 F1 values are optimistic, because the thresholds were chosen
there. These threshold metrics have no intervals.

| Class | Model | **F1, fold 10** | F1, fold 9 | Sensitivity, fold 10 | Specificity, fold 10 |
|---|---|---|---|---|---|
| NORM | CNN | **0.86** | 0.87 | 0.93 | 0.82 |
| NORM | Gradient boosting | **0.80** | 0.83 | 0.86 | 0.76 |
| MI | CNN | **0.74** | 0.73 | 0.79 | 0.88 |
| MI | Gradient boosting | **0.63** | 0.66 | 0.72 | 0.80 |
| STTC | CNN | **0.77** | 0.75 | 0.83 | 0.89 |
| STTC | Gradient boosting | **0.64** | 0.66 | 0.80 | 0.77 |
| CD | CNN | **0.75** | 0.77 | 0.70 | 0.95 |
| CD | Gradient boosting | **0.69** | 0.72 | 0.64 | 0.94 |
| HYP | CNN | **0.60** | 0.60 | 0.67 | 0.92 |
| HYP | Gradient boosting | **0.61** | 0.61 | 0.66 | 0.93 |
| macro | CNN | **0.74** | 0.74 | 0.78 | 0.89 |
| macro | Gradient boosting | **0.67** | 0.69 | 0.74 | 0.84 |

CNN errors on fold 10 (counts are means over seeds; a record can carry several labels):

- Of 198 false MI alarms, 89 records are labelled STTC and 81 CD.
- Of 172 false STTC alarms, 102 records are labelled MI.
- Of 147 missed CD records, 47 have no other label.

Macro AUROC is lower for records with several labels than with one (CNN 0.891 against
0.916; GBM 0.829 against 0.871). This is descriptive only: the two groups also differ in their
mix of classes. Only 28 test records exceed 5 mV, too few to
draw conclusions about large amplitudes. All subgroup results are in
[reports/fold10/run1/](reports/fold10/run1/).

## Limitations

- **One dataset, no external validation.** Nothing here shows how the models behave on
  recordings from other hospitals, devices or populations.
- **Probabilities are not calibrated.** Do not read an output of 0.8 as an 80% chance. The
  best thresholds also differ considerably between CNN seeds.
- **Gradient boosting was chosen on fold 9**, over logistic regression (macro AUROC 0.887
  against 0.872). Fold 9 also chose when each CNN stopped training.
- **The labels are superclasses derived from PTB-XL's diagnostic statements.** They are
  coarse, and any errors in the annotations carry over. A statement counts whatever its
  recorded likelihood.
- **Records with none of the five labels were left out** (411 of 21,799).
- **Only the 100 Hz recordings were used.**
- **The intervals reflect test-set sampling only.** They do not include variation from
  retraining. Gradient boosting was trained once. The CNN's seed-to-seed variation is separate:
  the standard deviation over 3 seeds on fold 10 is 0.002 for macro AUROC and 0.002 for macro
  AP.
- **The baseline is limited.** It uses global per-lead statistics and no beat-level morphology
  (such as ST level or QRS width), so the CNN's lead is relative to that baseline, not to
  feature-based methods in general.
- **Not for clinical use.**

## Model card

| | |
|---|---|
| Task | Which of NORM, MI, STTC, CD and HYP apply to a recording (several can) |
| Input | 12 leads, 10 seconds, 100 Hz, in millivolts |
| Output | One score from 0 to 1 per class (uncalibrated) |
| CNN | Residual 1D network, about 479,000 parameters; per-lead normalisation stored in the model |
| GBM | One classifier per class on 99 features: per-lead statistics, band powers, heart rhythm |
| Training data | PTB-XL folds 1-8, 17,084 records |
| Intended use | Learning and research |
| Out of scope | Any clinical or diagnostic use |

The weights are not in the repository.

## Labels and data

| Label | Meaning |
|---|---|
| NORM | Normal ECG |
| MI | Myocardial infarction |
| STTC | ST/T change |
| CD | Conduction disturbance |
| HYP | Hypertrophy |

The split uses PTB-XL's `strat_fold` column, and a test checks that no patient is in more than
one split.

| Split | Folds | Records | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|---|
| Train | 1-8 | 17,084 | 7,596 | 4,379 | 4,186 | 3,907 | 2,119 |
| Validation | 9 | 2,146 | 955 | 540 | 528 | 495 | 268 |
| Test | 10 | 2,158 | 963 | 550 | 521 | 496 | 262 |

## How to run

Requires Python 3.13.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .

python -m ecg.download   # metadata and 100 Hz recordings into data/ (about 0.6 GB)
python -m ecg.data       # build the cached arrays (about 1 GB) and print class counts
python -m ecg.baseline   # train the baselines and write fold-9 results to reports/
python -m ecg.quality    # report failed heartbeat detection and heart rates
python -m ecg.train      # train the CNN with 3 seeds
python -m ecg.compare    # compare the CNN with gradient boosting on fold 9
pytest
```

Tests that need the real dataset are skipped if it has not been downloaded.

`python -m ecg.final_eval` reproduces the fold-9 check of the final evaluation. It only runs
with the exact frozen model files, identified by checksum. Those are not published, so on a
fresh clone it refuses to run.

## Repository layout

| Path | Contents |
|---|---|
| `src/ecg/` | Download, labels, data loading, features, models, training and evaluation |
| `tests/` | Tests, run by GitHub Actions on every push |
| `reports/` | Committed results and figures |
| `DECISIONS.md` | Design decisions and their reasons |

## Planned, not yet built

- An HTTP inference service (FastAPI) and a Dockerfile
- The CNN weights as a GitHub release, with checksums

## Licence

The code is released under the [MIT licence](LICENSE). The PTB-XL data is not covered by it and
has its own licence, described below.

## Data attribution and citation

This project uses PTB-XL version 1.0.3, available on PhysioNet under the
[Creative Commons Attribution 4.0 licence](https://creativecommons.org/licenses/by/4.0/).
Changes made for this project: only the 100 Hz signals are used, SCP statements are mapped to
five superclasses, and unlabelled records are left out. No recordings are redistributed here.

Cite, as the [PhysioNet page](https://physionet.org/content/ptb-xl/1.0.3/) asks:

1. **The dataset version used (1.0.3):** Wagner, P., Strodthoff, N., Bousseljot, R., Samek, W., &
   Schaeffter, T. (2022). PTB-XL, a large publicly available electrocardiography dataset
   (version 1.0.3). *PhysioNet*. RRID:SCR_007345. <https://doi.org/10.13026/kfzx-aw45>
2. **The original publication:** Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D.,
   Lunze, F. I., Samek, W., & Schaeffter, T. (2020). PTB-XL, a large publicly available
   electrocardiography dataset. *Scientific Data*, 7, 154.
   <https://doi.org/10.1038/s41597-020-0495-6>
3. **The standard PhysioNet citation:** Pollard, T., Moody, B. E., Lehman, L., Gow, B.,
   Fernandes, C., Xie, C., Johnson, A., Mark, R. G., & Heldt, T. (2026). PhysioNet as a global
   platform for biomedical research. *Nature Health*.
   <https://doi.org/10.1038/s44360-026-00096-z>
