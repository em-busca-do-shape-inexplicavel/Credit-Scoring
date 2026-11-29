# Credit-Scoring

Phase 4: educational monitoring of a credit-default classifier. The focus is
data contracts, simulated data/concept drift, observability and governance.
This is not a production lending or credit-approval system.

## Dataset

Use [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients),
30,000 historical records from Taiwan. Target: next-month default (1 versus 0).
Credit limit is not income. Future production batches will be simulated, not
claimed as observed chronological cohorts. Consult upstream attribution and
license terms before redistributing data. Raw records are excluded from Git.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt -e ".[dev]"
python scripts/download_data.py
python -m nbconvert --to notebook --execute --inplace notebooks/01_data_understanding.ipynb
```

The downloader refuses to overwrite existing data and records a SHA-256 digest.
The first notebook reports aggregate statistics only. IDs must not become model
features; demographic attributes require an explicit fairness/privacy review.

## Delivery plan

1. Data understanding and provenance — current phase.
2. Separate reference/evaluation/production data; Pandera contracts and rejection tests.
3. Reproducible baseline, metrics and frozen model.
4. Control, invalid-data, data-drift and synthetic concept-drift scenarios; Evidently reports.
5. MLflow execution tracking, centralized logs, operational metrics and alerts.
6. Governance, causal limitations, reproducibility checks and five-minute STAR video.

Each phase uses a feature branch and semantic commits. Later-phase requirements
are not implemented yet. Governance and the video link must be completed before
submission; drift alone does not establish performance degradation or causality.
