# Local Claims Intelligence Dashboard

Run from the repository root in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dashboard.txt
python run_pipeline.py
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501). The app reads CSVs from `outputs/bi_exports/`. Re-run `python run_pipeline.py` whenever the synthetic dataset is regenerated.

Pages: Executive Overview; Fraud & Provider Monitoring; AI Model Performance; Operations & Data Quality.

All data is synthetic. Provider anomaly flags are investigation signals, not proof of fraud. Model results are experimental and are not validated real-world performance.
