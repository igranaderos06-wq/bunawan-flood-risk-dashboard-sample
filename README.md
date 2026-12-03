# Bunawan Brook Flood Risk Dashboard

Interactive Streamlit dashboard for the capstone proposal "Flood Damage and Casualty Pattern Mining Using Clustering and Association Rules".

## Run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Files

- `app.py` - six-module Streamlit interface (Data Exploration, Data Mining, Interactive Visualization, Interpretation and Insights, Decision Support, Reporting)
- `mining.py` - K-Means, hierarchical clustering, Apriori / FP-Growth rules, watchlist scoring, insights
- `data.py` - simulated sample data and feature engineering
- `.streamlit/config.toml` - colour theme

## Using real data

Choose "Upload CSV" in the sidebar. Required columns:
`event_id, event_date, cause, purok, depth_m, duration_days, rainfall_mm, families_affected, persons_displaced, houses_damaged, damage_php_m, dead, injured, missing, onset`
(`onset` is Day or Night). Use the "Download CSV template" button for the exact format.

## Notes

- The sample data is simulated. Do not cite it as official statistics.
- In the sample data, `severity` is assigned by a fixed rule (see `_severity` in `data.py`), so rules such as "deep + night -> High" partly reflect that rule. With real data, use the official classification or index terciles.
- Rules show co-occurrence, not causation. Validate watchlist flags with the MDRRMO before use.

## Map

The map is centred on Bunawan Brook (8.1594 N, 126.0106 E). Individual purok positions in `puroks.csv` are placeholders offset around that point. Replace them with real coordinates (columns: `purok, lat, lon`) for an accurate purok-level map.
