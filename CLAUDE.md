# CLAUDE.md

## Project

ECG classification on the open PTB-XL dataset (PhysioNet). Public repository.

It is a learning and research project, **not a clinical tool**. State this in the README. Use public data only, never real patient data.

Write readable code and explain each non-obvious choice briefly.

## Rules of engagement

- Propose a plan and wait for approval before implementing a new stage.
- Never `git push`, force-push, delete files, or run destructive commands without asking first.
- Never commit data, model weights, `.venv/`, or secrets. `data/`, `.venv/`, and checkpoints are gitignored.
- Small commits on feature branches (for example `data-loading`, `baseline`, `cnn`) with clear messages. Each stage must leave the repo working and committed.
- Log every design decision with its reason in `DECISIONS.md` (date, decision, alternatives considered, why).
- Prefer simple and correct over clever. Do not chase state-of-the-art scores.

## Data

- PTB-XL: version 1.0.3, 21,799 ten-second 12-lead ECGs from 18,869 patients. Use the 100 Hz version (`records100/`).
- Files: `ptbxl_database.csv` (metadata, `scp_codes`, `strat_fold`, `patient_id`), `scp_statements.csv` (code to superclass mapping).
- Load the data into memory once (about 1 GB as float32) and cache the processed arrays under `data/` (gitignored).
- Cite the dataset and the original publication in the README (Wagner et al., 2020, Scientific Data).

## Labels

- The five diagnostic superclasses: NORM, MI, STTC, CD, HYP.
- Multi-label task: one ECG can have several labels. Use sigmoid outputs with binary cross-entropy, not softmax.
- `scp_codes` is stored as text; parse it and map to superclasses via `scp_statements.csv`.
- Sanity check on the class counts: roughly NORM 9514, MI 5469, STTC 5235, CD 4898, HYP 2649. Flag large deviations.

## Splits (do not deviate without logging it in DECISIONS.md)

- Use the official `strat_fold` column: train on folds 1-8, validate on fold 9, test on fold 10.
- Never tune on fold 10.
- Add a test that verifies no `patient_id` appears in more than one split.

## Metrics

- Per-class AUROC and macro AUROC, plus precision-recall curves per class.
- Never report accuracy alone (class imbalance).
- Report results in a table in the README, and include an error analysis of where the models fail.

## Models

1. Baseline: handcrafted per-lead features with logistic regression or gradient boosting.
2. A small 1D CNN in PyTorch.

Compare them honestly on the same splits and metrics. Fixed random seeds everywhere.

## Engineering

- Python virtual environment, `requirements.txt` with pinned versions, `src/` package layout, pytest tests for data loading, label mapping and the split check.
- GitHub Actions CI runs the tests on CPU on every push.
- README sections: problem statement, how to run, results table, limitations, dataset citation.
- FastAPI + Docker inference endpoint is optional. Only do it if everything else is finished.

## Priority order

1. Data loading, labels, official folds, baseline, evaluation, tests, CI, README.
2. 1D CNN and the comparison with the baseline.
3. FastAPI + Docker, only if time remains.

## Hardware

- Development machine: Arch Linux laptop with an AMD integrated GPU. No CUDA. Use CPU-only PyTorch (install from the PyTorch CPU wheel index).
- Optional training machine: Windows 11 desktop with a GTX 1080 (Pascal, sm_61). PyTorch CUDA wheels newer than cu126 do not support it. On that machine install `torch<2.15` from the cu126 index and verify with a real CUDA operation, not just `torch.cuda.is_available()`.
- Make the device configurable (`--device cpu|cuda`). Never require CUDA. Keep `requirements.txt` CPU-compatible, and document the GPU setup in the README.
- Keep the CNN small so it trains in reasonable time on CPU.
