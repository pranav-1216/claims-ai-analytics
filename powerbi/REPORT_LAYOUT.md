# Report layout and data dictionary

## Report pages

| Page | Purpose | Primary source tables |
|---|---|---|
| Claims overview | Volume, paid/rejected mix, monthly rejection trend, claim-level risk | claims_scored, monthly_trend, rejection_by_reason |
| Provider monitoring | Surface unusual billing patterns for review | anomalies, provider_billing_vs_peers |
| Model & operations | Risk distribution, model drivers, process bottlenecks, data quality and NLP extraction | risk_tiers, feature_importance, bottlenecks, process_variants, dq_report, nlp_extraction_eval |

## Exported table meanings

- **claims_scored** — one row per cleaned claim with claim ID, provider, billed amount, status, model rejection-risk score and risk tier.
- **monthly_trend** — monthly claim count, rejection rate percentage and allowed amount total.
- **rejection_by_reason** — rejected claim counts and billed amount at risk by rejection reason.
- **anomalies** — provider-level anomaly scores and flags, plus synthetic seeded-FWA evaluation labels.
- **provider_billing_vs_peers** — average billed amount compared with providers in the same specialty.
- **risk_tiers** — claim counts and observed rejection rate by model risk tier.
- **feature_importance** — feature importance from the Gradient Boosting rejection model.
- **process_variants** — workflow path and number / percentage of cases following it.
- **bottlenecks** — count and average / median waiting time before workflow activities.
- **dq_report** — failed rows, total rows, pass rate and severity for data-quality checks.
- **nlp_extraction_eval** — extraction accuracy, recall when a field is present, and false-positive count by extracted field.

## Model / metric cautions

- ROC-AUC measures ranking discrimination; it is not classification accuracy.
- The anomaly model finds unusual provider patterns; it does not establish fraud.
- NLP results are based on synthetic template transcripts.
- Summary exports are aggregated independently. Do not create arbitrary relationships between every summary table. Keep them as separate visual sources unless you design a valid shared dimension.
- The current pipeline does not export a date field in claims_scored, so use monthly_trend for month-level visuals. Do not claim claim-level date slicers are available from that table.
