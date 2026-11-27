# Power BI dashboard setup

This folder contains the Power BI build assets for the Claims Analytics & AI Pipeline. The Python pipeline creates the CSV data; Power BI Desktop turns those CSVs into an interactive report.

## 1. Generate the data

From the repository root, activate your virtual environment and run:

```powershell
.\.venv\Scripts\Activate.ps1
python run_pipeline.py
```

Confirm that `outputs/bi_exports/` contains files such as `claims_scored.csv`, `monthly_trend.csv`, `rejection_by_reason.csv`, `anomalies.csv`, `risk_tiers.csv`, `feature_importance.csv`, `process_variants.csv`, `bottlenecks.csv`, `dq_report.csv`, and `nlp_extraction_eval.csv`.

## 2. Import the CSV files

1. Open **Power BI Desktop**.
2. Choose **Home → Get data → Folder**.
3. Select the absolute path to this repository's `outputs/bi_exports` folder.
4. Choose **Combine & Transform Data** (or load the individual CSVs).
5. Keep the source table names based on the CSV filenames, without the `.csv` extension.
6. In Power Query, check data types:
   - `claims_scored[billed_amount]`, `claims_scored[rejection_risk]`: Decimal number.
   - `monthly_trend[rejection_rate_pct]`, `monthly_trend[paid_amount]`: Decimal number.
   - `monthly_trend[n_claims]`, `risk_tiers[n_claims]`, `rejection_by_reason[n_claims]`: Whole number.
   - `anomalies[anomaly_score]`, `feature_importance[importance]`: Decimal number.
7. Select **Close & Apply**.

The optional Power Query examples are in `PowerQuery_M.pq`. They show a folder parameter and typed CSV-loading pattern; use the individual query expressions in Power Query's Advanced Editor.

## 3. Create measures

Open **Modeling → New measure** and add the measures from `Measures.dax` one by one. If your Power BI locale uses semicolons as separators, replace commas accordingly.

## 4. Build the report pages

### Page 1 — Claims overview
- Cards: Total Claims, Rejected Claims, Rejection Rate, Billed Amount.
- Line chart: `monthly_trend[month]` vs `monthly_trend[rejection_rate_pct]`.
- Clustered column chart: `rejection_by_reason[rejection_reason]` vs `rejection_by_reason[n_claims]`.
- Table: `claims_scored[claim_id]`, provider, billed amount, risk score and risk tier.
- Slicers: `claims_scored[status]`, `claims_scored[risk_tier]`, `claims_scored[provider_id]`.

### Page 2 — Provider monitoring (FWA signals)
- Bar chart: `anomalies[provider_id]` vs `anomalies[anomaly_score]`, sorted descending; Top N = 10.
- Table: provider ID, anomaly score, anomaly flag and seeded evaluation flag.
- Bar chart: `provider_billing_vs_peers[provider_id]` vs `ratio_to_specialty_avg`.
- Add a note: anomaly flags are investigation signals, not proof of fraud.

### Page 3 — Model & operations
- Column chart: `risk_tiers[risk_tier]` vs `risk_tiers[n_claims]`.
- Bar chart: `feature_importance[feature]` vs `feature_importance[importance]`.
- Bar chart: `bottlenecks[activity]` vs `bottlenecks[mean]`.
- Bar chart: `process_variants[variant]` vs `process_variants[cases]` (Top 10).
- Table: `dq_report[table]`, check, failed rows and pass rate.
- Cards using the process and NLP measures below.

## 5. Refresh after rerunning Python

When new CSVs are generated, keep the same folder location and filenames. In Power BI choose **Home → Refresh**. If you move the project, update the folder source path in Power Query.

## Important interpretation notes

- All records are synthetic. Metrics demonstrate the pipeline workflow, not expected performance on real insurance claims.
- The rejection model's ROC-AUC is approximately 0.77; this is not 77% accuracy.
- NLP macro-F1 of 1.00 is on template-generated synthetic transcripts.
- The seeded FWA flag exists only to evaluate the synthetic anomaly exercise. In a real deployment, suspicious patterns require human review.
- The Python-generated PNG remains a static preview. The interactive report is authored and saved separately in Power BI Desktop as a `.pbix` file.
