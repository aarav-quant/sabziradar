# SabziRadar: early warning for tomato price spikes

Data Science & Visualization mini project, Aarav Jain (ENG24CT0025), guided by Mr. Sayed Faizan Qaser, Dept. of CST, DSU.

## Live dashboard
Deployed on Streamlit Community Cloud (link added after deployment).

## Run the dashboard
```
cd app
pip install -r requirements.txt
streamlit run app.py
```
It opens at http://localhost:8501. Six sections: Overview, Spike map, Who leads whom, Rain → price, Early warning, About the data.
Everything runs offline from the CSVs in `app/data` (the India map outline is bundled too).

## Data (all real, public)
- **Tomato prices and arrivals:** AGMARKNET daily mandi reports, as compiled in the open MandiLens dataset
  (github.com/heybadrinath/MandiLens, `data/published/all_market_history.parquet`). 18 markets, 30 Aug 2024 to 28 Sep 2026.
- **Rainfall:** IMD 0.25° gridded daily rainfall, weekly district totals vs normal, from the Climate Change at a Glance atlas
  (github.com/santa1309/climate_change_at_glance, `data/rainfall/weeks/*.json`).

## Re-run the analysis
Put the two raw sources in `analysis/raw/` (`all_market_history.parquet` and the `rainfall_weeks/` folder), then from `analysis/`:
`python prep.py && python panel.py && python leadlag.py && python episodes.py && python rain.py && python model.py`
(needs pandas, pyarrow, numpy, scikit-learn, statsmodels). Outputs go to `analysis/data/`; copy them to `app/data/` to refresh the dashboard.

## Key results
- 4 real spike episodes: Oct 2024, Aug 2025, Dec 2025, May 2026 (markets peaked at 1.5–4.8× their normal price).
- Producing hubs cross the spike line first (median 7.5 days after the first market) vs consumer cities (12.5 days). Thiruvananthapuram is last or near-last every time.
- Each city follows a specific hub with a 0–7 day lag (e.g. Mumbai ← Pimpalgaon Baswant 2 days, Kochi ← Madanapalli 2 days, Thiruvananthapuram ← Punganur 7 days). Hub → city Granger causality significant for all 9 cities.
- Excess rain in the growing belt is followed by higher prices 6–10 weeks later (r ≈ 0.30 Nashik–Pune, ≈ 0.17 Kolar–Chittoor).
- Early-warning model on an unseen test year (Oct 2025 to Sep 2026): AUC 0.66 vs 0.45 baseline, catches 64% of ≥30% jumps, 40% of alerts correct vs 27% by chance, median 4.7 weeks warning.

## Documents
- `docs/SabziRadar_DSV_Report.pdf`: project report
- `docs/SabziRadar_DSV_PPT.pptx`: presentation
