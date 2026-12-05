# Dashboards

Two versions of the same dashboard for exploring `tp_clean_with_pollution_indices.csv` and comparing linear regression models:

| | `static_site/` (GitHub Pages) | `dash_app/` (Python Dash) |
|---|---|---|
| Hosting | Any static host, including GitHub Pages | Needs a Python server (Render, Railway, Heroku, or local) |
| Models | Fit ahead of time by `build_static_data.py` | Fit live with scikit-learn, then cached |
| Charts | Plotly.js | Plotly via Dash |

Both have the same two tabs:

- **Data Exploration.** Filter by fuel group, prime mover and state. Shows summary tiles, the pollution index distribution, generation vs. emissions, totals by category, a correlation heatmap, the top 10 polluters and summary statistics (based on `Data Cleaning and EDA.ipynb`).
- **Linear Regression.** Pick a target, a model and a feature space:
  - **Targets:** fuel consumption, CO2, SO2, NOx, or the pollution index.
  - **Models:** OLS, RidgeCV, or LassoCV.
  - **Feature spaces:** normal or interaction variables.

  It shows train/test R² and RMSE, predicted vs. actual and residual plots for train and test, and the largest coefficients. The models use `pipeline_eia` and `pipeline_eia_interactions` from `../helper_functions.py`, the same pipelines as `All Models.ipynb`.

## Folder layout

```
dashboard/
├── README.md
├── requirements.txt          # Python packages for dash_app/ and build_static_data.py
├── build_static_data.py      # fits all 30 models -> static_site/data/*.json
├── dash_app/
│   ├── app.py                # Dash app (reads ../../tp_clean_with_pollution_indices.csv)
│   └── assets/style.css
└── static_site/              # what GitHub Pages serves
    ├── index.html
    ├── style.css
    ├── app.js
    └── data/
        ├── eda.json          # data used by the exploration tab
        └── models.json       # predictions + coefficients for every model fit
```

`.github/workflows/pages.yml`, at the repo root, deploys `static_site/`. GitHub only reads workflows from that location.

## Static site (GitHub Pages)

**Publish:**
1. On GitHub, go to **Settings → Pages → Build and deployment → Source** and choose **GitHub Actions**. This is a one-time step.
2. Push to `main`. The workflow deploys `dashboard/static_site` whenever anything in it changes. You can also run it by hand from the Actions tab.
3. The site appears at `https://<user>.github.io/<repo>/`.

**Update the model results.** Run this after changing the data, `helper_functions.py` or the model settings, then commit the new JSON files:
```bash
pip install -r dashboard/requirements.txt
python dashboard/build_static_data.py
```

**Preview locally.** Browsers block `fetch` from `file://`, so serve the folder rather than opening the file directly:
```bash
python -m http.server 8000 --directory dashboard/static_site
```
Then open http://localhost:8000.

## Dash app

**Run locally:**
```bash
pip install -r dashboard/requirements.txt
python dashboard/dash_app/app.py
```
Then open http://127.0.0.1:8050.

**Deploy.** On a Python host, use this start command:
```bash
gunicorn --chdir dashboard/dash_app app:server
```
