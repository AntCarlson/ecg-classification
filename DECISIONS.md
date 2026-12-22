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
