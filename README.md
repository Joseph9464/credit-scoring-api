# Explainable Financial Risk & Fraud Intelligence

An offline research portfolio comparing calibrated classifiers for credit default and anonymized card fraud. This extension is separate from the legacy Flask application; the latter is not deployed or endorsed for real financial decisions.

## Research pipeline

- UCI Default of Credit Card Clients: 30,000 historical observations.
- ULB/Worldline credit card fraud benchmark: 284,807 anonymized transactions, 492 positives, retrieved from the TensorFlow tutorial mirror.
- Logistic regression and histogram gradient boosting, with class-balanced training, separate probability calibration, validation-only model selection and frozen evaluation.
- Credit: stratified fit/calibration/validation/test splits; recorded demographic columns excluded from features and retained only for aggregate audit. Fraud: chronological cuts by elapsed time, excluding absolute time from features.
- ROC AUC, average precision, Brier score, log loss, reliability diagrams, global permutation importance, validation-budget review thresholds, group error-rate diagnostics and score PSI.
- Read-only Streamlit dashboard using aggregate metrics; no individual applicant or transaction scoring, no customer inputs, and no real credit or fraud decisions.

## Reproduce

Use Python 3.12:

```bash
python -m pip install -r streamlit_risk/requirements.txt scipy==1.15.3 scikit-learn==1.6.1 xlrd==2.0.1 pytest==8.3.5
python -m pytest -q tests/test_risklab.py
python -m risklab.data --output artifacts/raw
python -m risklab.evaluate --raw artifacts/raw --output artifacts/risk
mkdir -p demo_risk
cp artifacts/risk/*_metrics.json demo_risk/
streamlit run streamlit_risk/app.py
```

[UCI source](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (Yeh, 2009) · [Fraud source](https://www.openml.org/d/1597) (ULB/Worldline).

## Protocol and limitations

Model selection maximizes validation average precision; calibration uses a separate partition. Thresholds maximize validation review coverage within a fixed budget (20% credit, 1% fraud) and are frozen before test. A test-time threshold grid is descriptive, not an operating policy. Credit data have no useful longitudinal split; fraud data span only two days and do not provide customer identifiers for group splitting. Neither dataset establishes current banking performance. Group audits are descriptive, not proof of fairness or legal compliance; exclusion of demographic columns does not remove proxies. Permutation importance is not causal and cannot provide individual adverse-action reasons. No raw records or trained scoring model are published through the dashboard.

Results will be reported only after successful CI verification. This project is not a production decision system.
