# Power Plant Emissions Dashboard

The local Python app and GitHub Pages both serve `dashboard/static_site/`. The three views are Generation scenario, Data exploration and Linear regression. Changes to HTML, JavaScript, CSS or the model data appear in both places after the site files are deployed.

## Run locally

From the repository root:

```bash
python -m pip install -r dashboard/requirements.txt
python dashboard/dash_app/app.py
```

Open http://127.0.0.1:8050/. The analysis views also have direct links at `analysis.html#eda` and `analysis.html#reg`. For a static-only preview, run `python -m http.server 8017 --directory dashboard/static_site`.

## Rebuild predictions

The checked-in JSON files are ready to serve. After changing the dataset or model settings, run both commands in order:

```bash
python dashboard/build_static_data.py
python dashboard/build_scenario_data.py
```

The first script fits all 30 regression comparisons using the project pipelines. The second exports supported fuel and prime mover scenarios and their evaluation metrics.

## Publish

GitHub Pages uses the repository's Pages workflow to publish `dashboard/static_site`. On a Python host with Gunicorn, use `gunicorn --chdir dashboard/dash_app app:server` from the repository root.
