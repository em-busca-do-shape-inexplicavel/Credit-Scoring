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

1. Data understanding and provenance — implemented.
2. Separate reference/evaluation/production data; Pandera contracts and rejection tests — implemented.
3. Reproducible baseline, metrics and frozen model.
4. Control, invalid-data, data-drift and synthetic concept-drift scenarios; Evidently reports.
5. MLflow execution tracking, centralized logs, operational metrics and alerts.
6. Governance, causal limitations, reproducibility checks and five-minute STAR video.

Each phase uses a feature branch and semantic commits. Later-phase requirements
are not implemented yet. Governance and the video link must be completed before
submission; drift alone does not establish performance degradation or causality.

## Preparation and contracts

```bash
python -m pip install -c constraints.txt -e ".[dev]"
python scripts/prepare_data.py
python -m pytest -q
```

Preparation validates the complete input before creating outputs. Existing output
directories are never overwritten; use `--output data/processed-new` for a rerun.
With seed 42, stratified client-disjoint splits contain 18,000 reference, 3,000
validation, 3,000 test and 6,000 simulated-production rows. No preprocessing is
fitted here. Production labels are stored separately, for delayed evaluation only.
Never use IDs as model features or fit transforms on held-out data.

Contracts reject missing/extra columns, non-integer values, nulls, duplicate IDs,
nonpositive credit limits, invalid categories, negative payment amounts and ages
outside 18–100. This age range is a project ingestion policy, not a legal claim.
Negative bill balances are retained. Observed education codes 0/5/6, marriage 0,
and repayment -2/0 are preserved without inventing meanings; their treatment in
modeling must be documented later. Numeric-string coercion is deliberately off.

`summary.json` records aggregate split counts, source hash and a demonstration
that an invalid batch (age, credit limit and duplicate ID violations) is blocked.
No invalid batch reaches prediction. The production contract excludes the target;
the labeled contract requires a binary target. Tests use synthetic records.
The raw and processed CSVs remain local and ignored by Git. Current contracts
do not detect distribution drift; that is a separate upcoming phase.

This branch depends on `feat/data-understanding`; merge that PR first. When
reviewing the second phase before the first merge, compare against that branch.
