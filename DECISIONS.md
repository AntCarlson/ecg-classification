# Design decisions

Each entry records what was decided, what else was considered, and why.

| Date | Decision | Alternatives considered | Why |
|---|---|---|---|
| 2026-12-22 | Use PTB-XL, public data only | Other ECG datasets; real patient data | Open, large, labelled by cardiologists, ships with patient-wise folds. No privacy risk. |
| 2026-12-22 | Use the 100 Hz recordings (`records100/`) | 500 Hz recordings | Five times less data, so it fits in memory (about 1 GB) and trains on a CPU. |
| 2026-12-22 | Predict five diagnostic superclasses as a multi-label task (sigmoid + binary cross-entropy) | Softmax single-label; all 71 SCP statements | One ECG can have several diagnoses. Many of the 71 statements are too rare to evaluate. |
| 2026-12-22 | Official `strat_fold`: train 1-8, validate 9, test 10 | Random split; cross-validation | Keeps each patient in one split (no leakage) and makes results comparable with published work. |
| 2026-12-22 | Report per-class AUROC, macro AUROC and precision-recall curves | Accuracy | Classes are imbalanced, so accuracy alone is misleading. |
| 2026-12-22 | Compare a handcrafted-feature baseline with a small 1D CNN | CNN only; large pretrained model | A baseline shows whether the CNN's extra complexity is worth it. A small CNN trains on a CPU. |
| 2026-12-22 | Use PTB-XL version 1.0.3 and check class counts against its published table (21,799 records, 18,869 patients; NORM 9514, MI 5469, STTC 5235, CD 4898, HYP 2649) | Counts in the brief (21,837 records; 9528 / 5486 / 5250 / 4907 / 2655), which are from an earlier release | 1.0.3 is the current download. The differences are under 0.5%. |
| 2026-12-22 | Python 3.13 in the virtual environment and CI | System Python 3.15 or 3.14 | Mature wheel support for the scientific packages; also available for the Windows GPU machine. |
| 2026-12-22 | Drop records that have no diagnostic superclass | Keep them as all-negative examples | They are unlabelled for this task, not confirmed negatives. Dropping them is the usual PTB-XL benchmark setup. |
| 2026-12-22 | Count a diagnostic code whatever its likelihood value in `scp_codes` | Require a minimum likelihood | Matches the published counts and benchmark. A likelihood of 0 means "unknown", not "absent". |
| 2026-12-22 | Normalise each lead with mean and standard deviation from the training folds | Normalise each recording separately; no normalisation | Keeps amplitude differences between patients, which matter for hypertrophy, without using validation or test data. |
| 2026-12-22 | Unit tests run on a small synthetic dataset; tests needing real PTB-XL are skipped when it is absent | Download PTB-XL in CI; commit real records | CI stays fast and no data enters the repository. |
| 2026-12-22 | Evaluate fold 10 only after both models are frozen | Evaluate the baseline on fold 10 as soon as it is built | Stops test results from influencing CNN design. |
| 2026-12-22 | Pin direct dependencies only in `requirements.txt` | Pin the full `pip freeze` output | Short and readable. The trade-off is that indirect dependencies can change between installs. |
| 2026-12-22 | Download only the metadata and 100 Hz files, one by one from PhysioNet's AWS Open Data mirror, checked against PhysioNet's SHA-256 list | The full 1.7 GB archive from physionet.org | Fetches only what is used (about 0.6 GB on disk), can be resumed, and every file is verified. |
| 2026-12-22 | Cache signals as one float32 array of shape (records, 12 leads, 1000 samples) in millivolts, unnormalised | Read the WFDB files on every run; cache normalised values | Loading takes seconds instead of a minute. Each model can apply its own preprocessing. |
| 2026-12-22 | Baseline features: band-pass 0.5-40 Hz, then spread, extremes, skew, kurtosis and three band powers per lead, plus heart rate and beat irregularity (98 features) | Features from the raw signal; full waveform delineation (QRS width, ST level) | Filtering removes baseline drift. Simple features are easy to explain. The cost is that shape details such as ST elevation are not measured directly. |
| 2026-12-22 | Detect heartbeats on the squared 5-15 Hz signal averaged over all leads | Detect on lead II only; use an ECG library | One noisy or flat lead does not break detection, and it needs no extra dependency. |
| 2026-12-22 | One independent classifier per superclass | Classifier chains; one classifier per label combination | Matches the multi-label task and is the simplest option. |
| 2026-12-22 | Choose the baseline from three logistic regression and three gradient boosting settings by macro AUROC on fold 9 | Large hyperparameter search; cross-validation on folds 1-8 | Scores barely change between settings, so a larger search is not worth it. |
| 2026-12-22 | No class weights or resampling | Weighted loss; oversampling rare classes | AUROC and average precision depend only on how records are ranked, and even HYP has over 2,000 training examples. |
| 2026-12-22 | Gradient boosting without built-in early stopping | scikit-learn's automatic early stopping | It splits the training data at random, so one patient could be on both sides. |
| 2026-12-22 | Add `beats_detected` as a baseline feature (now 99 features) | Heart rate 0 and irregularity 0 alone; NaN for failed detection | Irregularity 0 after a failed detection looked like a perfectly regular rhythm. Logistic regression cannot take NaN. |
| 2026-12-22 | Report 95% bootstrap intervals (2,000 resamples of whole patients) and paired intervals for differences between models | Point estimates only; resampling single records | Shows whether a difference exceeds sampling noise. Records from one patient are not independent. |
| 2026-12-22 | Scalers are fitted on folds 1-8 only, inside an sklearn Pipeline, and a test checks it | Scaling the data before splitting or fitting | Avoids leaking validation or test statistics into the model. |
| 2026-12-22 | Do not add beat-level morphology features (ST level, Q depth, T amplitude, QRS width) now; optional ablation if time remains | Add them to the baseline before the CNN | The baseline uses only global per-lead statistics, so its weak MI result is plausibly because they cannot measure waveform shape. This is a hypothesis, not a result. The test is whether the CNN gains more on MI than on other classes. MI also has the most room to improve, so that test is suggestive rather than conclusive. |
| 2026-12-22 | CNN: 100 Hz records; plain binary cross-entropy first, without `pos_weight` or augmentation | Weighted loss and augmentation from the start | Start with the simplest version, so any later addition can be judged against it. |
| 2026-12-22 | CNN: train with 3 seeds; report mean and standard deviation of fold-9 macro AUROC and average precision, plus per-class values compared with the baseline | A single training run | Neural network results vary between runs. |
| 2026-12-22 | Fold 10 is not evaluated until the owner says so | Evaluate as soon as the CNN is trained | Keeps the test set out of every design choice. |
| 2026-12-22 | Fold-10 signals were used once, with no labels or model, to count failed beat detections (result: 0 failures). No model has made predictions on fold 10, and it is otherwise not used for modelling. Earlier, in data loading, its class counts were reported and its signals were included in whole-dataset amplitude and flat-lead checks | Leave fold 10 out of the descriptive report | Recorded for transparency. None of these checks led to a change in a model or its preprocessing. |
| 2026-12-22 | Leave the heartbeat detector unchanged although 18 of 17,084 training records (about 0.1%) have no heart rate (2) or one below 30 bpm (16) | Tune the detector's threshold | Too few records to matter for the results. The cause has not been verified. |
| 2026-12-22 | CNN: residual 1D network with about 479,000 parameters; average over time before the output layer | Deeper published architectures; recurrent or transformer models | Small enough to train on a laptop CPU and to explain layer by layer. |
| 2026-12-22 | CNN training: AdamW, learning rate 0.001, weight decay 0.01, batch 64, dropout 0.3, at most 40 epochs, stop after 7 without a better fold-9 macro AUROC; seeds 42, 43, 44 | Learning-rate schedules; hyperparameter search | Common starting values, fixed before the first full run. |
| 2026-12-22 | CNN metrics are the mean over seeds; in each bootstrap resample the metric is averaged over seeds and compared with gradient boosting on the same records | Average the three models' predictions (an ensemble); report the best seed | Describes what one trained CNN achieves. An ensemble would give the CNN an advantage the baseline lacks. |
| 2026-12-22 | Pin PyTorch 2.14.1, installed from the CPU index by `requirements.txt` | Latest PyTorch | The newest version that also has CUDA builds for the GTX 1080, so both machines run the same version. |
| 2026-12-23 | Result of the morphology hypothesis: on fold 9 the CNN's gain over gradient boosting is not larger for MI (AUROC +0.052, AP +0.104) than for STTC (+0.057, +0.114); CD is +0.051, +0.063; HYP shows no gain (+0.002, -0.003) | Read the large MI gain as confirmation | The prediction of a gain specific to MI is not supported. Larger gains on MI, STTC and CD would fit a general benefit from waveform shape, but that reading was formed after seeing the results and is untested. |
| 2026-12-23 | Add an MIT licence, PTB-XL attribution and citation, and a short model card in the README | No licence | Says how the code may be reused, credits the data, and states what the models are for and not for. |
| 2026-12-23 | After fold 10, publish the final CNN weights as a GitHub release asset with its SHA-256 in the README; the API loads the file named by `MODEL_PATH`, and mounting a local file is documented | Commit weights; require every user to train | Visitors can run the API without training, and weights stay out of git history. |
| 2026-12-23 | Use the CPU-only PyTorch index in CI and the Dockerfile | Default PyPI wheels, which include CUDA on Linux | Much smaller and faster to install. CI already does this through `requirements.txt`. |
| 2026-12-23 | `ecg.final_eval` scores fold 10 only with `--final`; another run also needs `--rerun --reason`. Runs are logged in `reports/fold10/runs.log` before scoring starts, and each has its own output folder | Rely on care; overwrite outputs | Prevents accidental test-set runs and keeps every run. A run that crashes partway still counts. |
| 2026-12-23 | A fold-10 run first reproduces the reported fold-9 numbers and stops if they differ (a logged `--rerun` may continue), and requires `src/` to be committed | Score fold 10 straight away | Catches changed code or data before the test set is used, and ties each run to a commit. |
| 2026-12-23 | Subgroup results (one or several labels, amplitude above or below 5 mV) are point estimates per model and seed, without intervals | Bootstrap intervals for every subgroup | The protocol asks for intervals on the main metrics only, and one subgroup has just 37 records on fold 9. |
| 2026-12-23 | Dry run on fold 9: all 120 numbers in the reported table were reproduced | - | Protocol step 1. Threshold metrics in the dry run are optimistic, because thresholds are chosen on the same fold. |
| 2026-12-23 | A fold-10 run saves per-record predictions of all four models to `checkpoints/final_eval/` (gitignored) and logs the file's SHA-256 in `runs.log`. Any later analysis of them is labelled exploratory and must not change the models | Save metrics only | Later analysis does not need another scoring run, and the checksum shows the predictions were not altered. |
| 2026-12-23 | The final run draws ROC and precision-recall curves (per class and macro, CNN against gradient boosting) for the README. The plots are presentation only and change no evaluation choice | Precision-recall curves only, one line per seed | Easier to read. The CNN line is the mean curve of the seeds with their range; macro curves are point-by-point means, so their areas can differ slightly from the reported macro values. |
| 2026-12-23 | Outcome of the single fold-10 run (code `0ab44ba`, `reports/fold10/`). Primary result: CNN minus gradient boosting, macro AUROC +0.050 (95% interval 0.042 to 0.058) | - | Reported as the protocol requires, whatever the result. |
| 2026-12-23 | Gradient boosting's drop from fold 9 to fold 10 (macro AUROC 0.887 to 0.873) is unexplained. It is consistent with sampling variation plus mild selection on fold 9 | Attribute it to a specific cause | Borderline: the drop is about 2 standard errors of a difference between two independent folds (estimated from the interval widths), and choosing among settings can account for only a small part, since they differed by under 0.003. |
| 2026-12-23 | The HYP gain of the CNN is small and uncertain (AUROC +0.015, -0.000 to 0.030; AP +0.035, 0.004 to 0.064) | Report a gain, or no gain | Fold 9 showed none, and the fold-10 AUROC interval reaches zero. |
| 2026-12-23 | The CNN's per-class gains are not ranked | Name the class that gains most | Their intervals overlap, the order differs between AUROC and AP, and it changed between folds. No claim is made about why any class changed. |
| 2026-12-23 | Fold 10 is spent. No later change to a model, feature, threshold or preprocessing may use it; analysis of the saved predictions is labelled exploratory | Keep using fold 10 as a test set | Once results are seen, a choice informed by them would make the test score optimistic. |
| 2026-12-23 | GPU instructions removed from the README; `--device cuda` stays | Keep or move the instructions | Removed because untested; CPU training is sufficient. |

## Final evaluation on fold 10: frozen protocol

**Status: Accepted (2026-12-23). Committed before any fold-10 run; nothing in it has been run.**
It does not change after fold 10 has been scored.

### Models (no retraining, no refitting on fold 9)

| Model | File in `checkpoints/` | SHA-256 |
|---|---|---|
| Gradient boosting (rate 0.05, 300 trees, 99 features) | `baseline.joblib` | `a38870f51858ba0c380af4fb9851827db87e644bf80c9729aa7388c99040ece3` |
| CNN, seed 42 (best epoch 7) | `cnn_seed42.pt` | `a981017c78823f90d8816993be4c42d0ad85b0515cc57c9f8bd55a2b6d8ba275` |
| CNN, seed 43 (best epoch 11) | `cnn_seed43.pt` | `eb69bc0149c01f80737a433fadbede338c8cc9a2d32a76469418175c547d98ee` |
| CNN, seed 44 (best epoch 10) | `cnn_seed44.pt` | `aa6253d4dccc717587da0c7cb0d99c14f54a7444e5a391a98e7f863769fc7421` |

Trained on folds 1-8 with the code at commit `588662c`. Logistic regression is not
evaluated on fold 10; its role was model selection on fold 9.

### Records, metrics and intervals

- All labelled fold-10 records (2,158). None are excluded for signal quality.
- Per class and macro: AUROC and average precision, with prevalence. Precision-recall curves.
- CNN: mean and standard deviation over the three seeds. No ensemble, no best seed.
- 95% percentile intervals from 2,000 bootstrap resamples of whole patients, seed 42.
- Paired differences, CNN minus gradient boosting, on the same resamples.
- **Primary result:** the difference in macro AUROC. Everything else is secondary, and no
  correction is made for the number of comparisons.

### Error analysis (fixed in advance)

- One threshold per model and class, the one with the highest F1 on fold 9, then applied
  unchanged to fold 10. Each CNN seed gets its own.
- Per class: sensitivity, specificity, precision and F1 at that threshold.
- Which other labels the missed and false-positive records carry.
- Results split by one label against several, and by largest amplitude above or below 5 mV.
- Anything looked at beyond this list is labelled exploratory.

### Procedure

1. Write the evaluation script and tests. Run it on fold 9 and check that it reproduces
   the reported numbers exactly.
2. Commit the script. The owner approves the fold-10 run.
3. The script verifies the checksums, then scores fold 10 once.
4. Commit all outputs, including the per-seed values.

### Reporting

- Results are reported whatever they turn out to be, including if the CNN's advantage
  shrinks or disappears, next to the fold-9 results.
- No model, feature, threshold or preprocessing changes in response to fold-10 results.
  Any later experiment is reported as made after the test set was seen.
- If a bug in the scoring script is found after the run, it is fixed and rerun. Both runs'
  outputs are kept in the repository and reported, with what was wrong.
- Disclosure: fold 10's class counts, amplitude and flat-lead checks and beat-detection
  count were seen earlier (see above). No model has made predictions on it.
