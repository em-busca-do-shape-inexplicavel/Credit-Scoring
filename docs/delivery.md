# Delivery checklist and STAR script

## Assignment evidence

| Requirement | Evidence |
| --- | --- |
| Financial binary dataset >=5,000 rows | UCI 350, 30,000 rows; notebook 01 |
| Baseline and isolated reference/production | notebooks 02/03, baseline report |
| Three or more strict rules and rejected ingestion | Pandera schema and tests |
| At least two shifted variables and statistical report | X1/X18 scenarios, KS tests, Evidently HTML |
| Concept drift and causal discussion | Synthetic conditional label mechanism; README |
| Operational and model monitoring | MLflow parent/four children, events, CPU/RSS and alerts |
| Privacy, retention, legal basis, bias | README governance plan, with implemented/proposed distinction |
| Organized semantic commits | Feature branches and coauthor trailers |
| STAR video <=5 minutes | Pending |

## Fresh-checkout reproduction

Use Python 3.12 on Linux/WSL and the environment setup in README, then:

```bash
python scripts/download_data.py
python scripts/prepare_data.py
python scripts/train_baseline.py --report tracking/reproduction/baseline.json
python scripts/monitor_pipeline.py
python -m ruff check src scripts tests
python -m pytest -q
mlflow server --backend-store-uri sqlite:///tracking/mlflow.db --host 127.0.0.1 --port 5000
```

Wait for monitoring to finish before starting the server on first use. Historical
reports are tracked; use a separate destination for new measurements. Existing
data/model paths refuse overwrite. Do not blindly rerun the sequence in an
existing workspace. Notebooks 03/04 review historical evidence, while new runs
contain new measurements. Constraints pin primary dependencies, not a full lock.

## Five-minute video

- 0:00–0:35 Situation: silent degradation of credit models; academic simulation.
- 0:35–1:00 Task: prevent bad data, detect changes, observe runs, document governance.
- 1:00–1:45 Action: show contracts, rejected batch and disjoint splits.
- 1:45–2:20 Action: baseline and validation-selected threshold; recall/precision tradeoff.
- 2:20–3:25 Action: compare control, data drift and synthetic concept drift in reports.
- 3:25–4:15 Result: MLflow parent/four children, three alerts, blocked ingestion,
  attached HTML and resource metrics. Child duration is import time, not inference latency.
- 4:15–4:50 Result: privacy, proposed retention, bias and causal limitations.
- 4:50–5:00 Closing: lessons learned and repository link.

Prepare services beforehand. Hide credentials and individual data. Do not spend
recording time waiting for installations or report generation.

## Team actions before submission

- [ ] Assign governance owners and confirm academic data-use requirements.
- [ ] Reconcile checklist against the PDF and course portal deadline.
- [ ] Confirm all PR merges and remote CI; respect branch dependencies.
- [ ] Inspect aggregate artifacts for disclosure before public distribution.
- [ ] Record <=5 minutes, publish and test viewer access.
- [ ] Insert the real video URL in README and commit the update.
- [ ] Submit repository and video links through the course portal.
