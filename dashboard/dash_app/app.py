"""
Power Plant Emissions Dashboard
===============================

Two tabs:
  1. Data Exploration - EDA modelled after 'Data Cleaning and EDA.ipynb'
  2. Linear Regression - fits the pipelines from 'helper_functions.py' / 'All Models.ipynb'
     for a chosen target, model type and feature space, and reports R^2, RMSE and
     train/test residual plots.

Run locally (from the repo root):
    pip install -r dashboard/requirements.txt
    python dashboard/dash_app/app.py      # then open http://127.0.0.1:8050

Deploy (Render, Heroku, etc.):
    gunicorn --chdir dashboard/dash_app app:server

The data file and helper_functions.py live in the repo root, two folders up.
"""

import os
import sys
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, Input, Output, dash_table, dcc, html
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
from helper_functions import pipeline_eia, pipeline_eia_interactions  # noqa: E402

# OneHotEncoder(handle_unknown="ignore") warns about categories that only appear in the
# test split; LassoCV can warn about convergence on the interaction feature space.
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*did not converge.*")

# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
df = pd.read_csv(os.path.join(REPO_ROOT, "tp_clean_with_pollution_indices.csv"))
df = df.drop(columns=["Pollution_Index_Standardized_2", "Unnamed: 0"])

TARGET_VARS = [
    "Fuel Consumption for Electric Generation (MMBtu)",
    "Tons of CO2 Emissions",
    "EIA Model Estimates of SO2 Emissions (Tons)",
    "EIA Model Estimates of NOx Emissions (Tons)",
    "Pollution_Index_Standardized",
]
TARGET_LABELS = {
    "Fuel Consumption for Electric Generation (MMBtu)": "Fuel consumption (MMBtu)",
    "Tons of CO2 Emissions": "CO2 emissions (tons)",
    "EIA Model Estimates of SO2 Emissions (Tons)": "SO2 emissions (tons)",
    "EIA Model Estimates of NOx Emissions (Tons)": "NOx emissions (tons)",
    "Pollution_Index_Standardized": "Pollution index (standardized)",
}
CATS = ["State", "Sector Group", "Sector Code", "Prime Mover Name", "Fuel Code",
        "Aggregated Fuel Group", "NERC Region", "Balancing Authority Code",
        "EIA Balancing Authority Region"]
NUMS = ["Generation (kWh)"] + TARGET_VARS
POLLUTANTS = TARGET_VARS[1:4]

# --------------------------------------------------------------------------------------
# Chart styling (reference palette: categorical slots in fixed order, recessive chrome)
# --------------------------------------------------------------------------------------
SERIES = ["#257de0", "#f47230", "#00b894"]     # first three categorical slots
OTHER = "#b3b3b3"                              # folded "Other" group
TRAIN_COLOR, TEST_COLOR = SERIES[0], SERIES[1]
POS, NEG = "#257de0", "#ec4647"                # diverging poles (blue <-> red)
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def style_fig(fig, height=420):
    fig.update_layout(
        template="plotly_white", height=height, font=dict(family=FONT, color=INK, size=13),
        margin=dict(l=60, r=20, t=50, b=50), paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        legend=dict(font=dict(color=INK_2), orientation="h", y=-0.18, x=0),
        hoverlabel=dict(font=dict(family=FONT)),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS,
                     tickfont=dict(color=INK_2), title_font=dict(color=INK_2))
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS,
                     tickfont=dict(color=INK_2), title_font=dict(color=INK_2))
    return fig


def fold_top3(series):
    """Keep the three most common categories, fold the rest into 'Other'."""
    top = series.value_counts().index[:3]
    return series.where(series.isin(top), "Other"), list(top)


def fmt(x):
    if pd.isna(x):
        return "-"
    ax = abs(x)
    if ax >= 1e9:
        return f"{x / 1e9:,.2f}B"
    if ax >= 1e6:
        return f"{x / 1e6:,.2f}M"
    if ax >= 1e3:
        return f"{x:,.0f}"
    return f"{x:,.3f}"


def stat_tile(label, value, sub=None):
    return html.Div(className="tile", children=[
        html.Div(label, className="tile-label"),
        html.Div(value, className="tile-value"),
        html.Div(sub or "", className="tile-sub"),
    ])


def dropdown(id_, options, value, multi=False, placeholder=None, clearable=False):
    return dcc.Dropdown(id=id_, options=options, value=value, multi=multi,
                        placeholder=placeholder, clearable=clearable or multi)


def control(label, component):
    return html.Div(className="control", children=[html.Label(label), component])


# --------------------------------------------------------------------------------------
# Tab 1: Data exploration
# --------------------------------------------------------------------------------------
def opts(col):
    return [{"label": v, "value": v} for v in sorted(df[col].dropna().unique())]


num_opts = [{"label": TARGET_LABELS.get(c, c), "value": c} for c in NUMS]
cat_opts = [{"label": c, "value": c} for c in CATS]

eda_tab = html.Div(className="tab-body", children=[
    html.Div(id="eda-tiles", className="tiles"),

    html.Div(className="filters", children=[
        control("Aggregated fuel group", dropdown("f-fuel", opts("Aggregated Fuel Group"), [], multi=True, placeholder="All")),
        control("Prime mover", dropdown("f-pm", opts("Prime Mover Name"), [], multi=True, placeholder="All")),
        control("State", dropdown("f-state", opts("State"), [], multi=True, placeholder="All")),
    ]),

    html.Div(className="card", children=[
        html.H3("Pollution index distribution"),
        html.P("Mean of the standardized CO2, SO2 and NOx emissions. The distribution is heavily "
               "right-skewed: most plants sit just below zero and a few large emitters reach 20+.",
               className="note"),
        dcc.Checklist(id="pi-zoom", options=[{"label": " Zoom to -1 to 3", "value": "zoom"}],
                      value=[], className="check"),
        dcc.Graph(id="pi-hist", config={"displaylogo": False}),
    ]),

    html.Div(className="card", children=[
        html.H3("Electric generation vs. emissions"),
        html.Div(className="filters", children=[
            control("Y variable", dropdown("sc-y", num_opts[1:], "Pollution_Index_Standardized")),
            control("Color by (top 3 groups, rest as Other)", dropdown("sc-color", cat_opts, "Prime Mover Name")),
            control("Axes", dcc.Checklist(id="sc-log", options=[{"label": " Log scale", "value": "log"}],
                                          value=[], className="check")),
        ]),
        dcc.Graph(id="gen-scatter", config={"displaylogo": False}),
    ]),

    html.Div(className="grid-2", children=[
        html.Div(className="card", children=[
            html.H3("Total by category"),
            html.Div(className="filters", children=[
                control("Measure", dropdown("bar-y", num_opts, "Tons of CO2 Emissions")),
                control("Group by", dropdown("bar-x", cat_opts, "Aggregated Fuel Group")),
            ]),
            dcc.Graph(id="cat-bar", config={"displaylogo": False}),
        ]),
        html.Div(className="card", children=[
            html.H3("Correlation between numeric variables"),
            dcc.Graph(id="corr-heat", config={"displaylogo": False}),
        ]),
    ]),

    html.Div(className="card", children=[
        html.H3("Top 10 highest-polluting plants"),
        html.P("Ranked by the standardized pollution index.", className="note"),
        dash_table.DataTable(id="top10", style_as_list_view=True, **{
            "style_table": {"overflowX": "auto"},
            "style_cell": {"fontFamily": FONT, "fontSize": 13, "padding": "6px 10px",
                           "textAlign": "left", "fontVariantNumeric": "tabular-nums"},
            "style_header": {"fontWeight": 600, "color": INK_2, "backgroundColor": "#f9f9f9"},
        }),
    ]),

    html.Div(className="card", children=[
        html.H3("Summary statistics"),
        dash_table.DataTable(id="describe", style_as_list_view=True, **{
            "style_table": {"overflowX": "auto"},
            "style_cell": {"fontFamily": FONT, "fontSize": 13, "padding": "6px 10px",
                           "textAlign": "right", "fontVariantNumeric": "tabular-nums"},
            "style_header": {"fontWeight": 600, "color": INK_2, "backgroundColor": "#f9f9f9",
                             "whiteSpace": "normal"},
        }),
    ]),
])


def filtered(fuels, pms, states):
    d = df
    if fuels:
        d = d[d["Aggregated Fuel Group"].isin(fuels)]
    if pms:
        d = d[d["Prime Mover Name"].isin(pms)]
    if states:
        d = d[d["State"].isin(states)]
    return d


# --------------------------------------------------------------------------------------
# Tab 2: Linear regression
# --------------------------------------------------------------------------------------
MODELS = {
    "ols": ("Linear regression (OLS)", lambda: LinearRegression()),
    "ridge": ("Ridge (RidgeCV)", lambda: RidgeCV(alphas=np.logspace(-3, 3, 13))),
    "lasso": ("Lasso (LassoCV, 5-fold)", lambda: LassoCV(cv=5, random_state=1, max_iter=10000, n_jobs=-1)),
}
FEATURE_SPACES = {
    "normal": ("Normal variables", pipeline_eia),
    "interactions": ("Interaction variables", pipeline_eia_interactions),
}

reg_tab = html.Div(className="tab-body", children=[
    html.Div(className="filters", children=[
        control("Predict (target)", dropdown("m-target", [{"label": TARGET_LABELS[t], "value": t} for t in TARGET_VARS],
                                             "Pollution_Index_Standardized")),
        control("Model", dropdown("m-model", [{"label": v[0], "value": k} for k, v in MODELS.items()], "lasso")),
        control("Feature space", dropdown("m-fs", [{"label": v[0], "value": k} for k, v in FEATURE_SPACES.items()], "normal")),
    ]),
    html.P("Predictors: the 9 categorical plant attributes (one-hot encoded) plus standardized "
           "Generation (kWh). The other targets are never used as predictors. 80/20 train/test "
           "split with random_state=6021. Interaction variables add every pairwise product "
           "(~13,000 features).", className="note"),
    dcc.Loading(type="dot", color=SERIES[0], children=[
        html.Div(id="m-tiles", className="tiles"),
        html.Div(className="card", children=[
            html.H3("Predicted vs. actual"),
            dcc.Checklist(id="m-log", options=[{"label": " Log scale (positive values only)", "value": "log"}],
                          value=[], className="check"),
            dcc.Graph(id="m-pred", config={"displaylogo": False}),
        ]),
        html.Div(className="card", children=[
            html.H3("Residuals vs. predicted"),
            html.P("Residual = actual - predicted. A good fit scatters evenly around zero.", className="note"),
            dcc.Graph(id="m-resid", config={"displaylogo": False}),
        ]),
        html.Div(className="card", children=[
            html.H3("Largest coefficients"),
            html.P("Coefficients are on standardized Generation and 0/1 dummies, so magnitudes are comparable.",
                   className="note"),
            dcc.Graph(id="m-coef", config={"displaylogo": False}),
        ]),
    ]),
])


@lru_cache(maxsize=32)
def fit_model(target, model_key, fs_key):
    """Fit once per (target, model, feature space); results are cached."""
    X_train, X_test, y_train, y_test, pipe = FEATURE_SPACES[fs_key][1](df, target, MODELS[model_key][1]())
    model = pipe[-1]
    names = pipe[:-1].get_feature_names_out()
    coef = pd.Series(model.coef_, index=[n.replace("encoder__", "").replace("numeric__", "") for n in names])
    return {
        "y_train": y_train.to_numpy(), "y_test": y_test.to_numpy(),
        "p_train": pipe.predict(X_train), "p_test": pipe.predict(X_test),
        "coef": coef, "alpha": getattr(model, "alpha_", None), "n_features": len(names),
    }


# --------------------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------------------
app = Dash(__name__, title="Power Plant Emissions Dashboard")
server = app.server  # for gunicorn

app.layout = html.Div(className="page", children=[
    html.Header(className="header", children=[
        html.H1("Power Plant Emissions Dashboard"),
        html.P("EIA 2024 plant-level generation, fuel use and CO2 / SO2 / NOx emissions "
               f"({len(df):,} plant / prime mover / fuel combinations)."),
    ]),
    dcc.Tabs(className="tabs", value="eda", children=[
        dcc.Tab(label="Data Exploration", value="eda", children=eda_tab,
                className="tab", selected_className="tab--selected"),
        dcc.Tab(label="Linear Regression", value="reg", children=reg_tab,
                className="tab", selected_className="tab--selected"),
    ]),
])


# ---------- EDA callbacks ----------
FILTERS = [Input("f-fuel", "value"), Input("f-pm", "value"), Input("f-state", "value")]


@app.callback(Output("eda-tiles", "children"), *FILTERS)
def eda_tiles(fuels, pms, states):
    d = filtered(fuels, pms, states)
    return [
        stat_tile("Rows", f"{len(d):,}", "plant / prime mover / fuel"),
        stat_tile("Plants", f"{d['Plant Code'].nunique():,}"),
        stat_tile("States", f"{d['State'].nunique()}"),
        stat_tile("Total generation", f"{d['Generation (kWh)'].sum() / 1e9:,.0f} TWh"),
        stat_tile("Total CO2", f"{d['Tons of CO2 Emissions'].sum() / 1e6:,.0f}M tons"),
    ]


@app.callback(Output("pi-hist", "figure"), *FILTERS, Input("pi-zoom", "value"))
def pi_hist(fuels, pms, states, zoom):
    d = filtered(fuels, pms, states)["Pollution_Index_Standardized"]
    if "zoom" in zoom:
        d = d[(d >= -1) & (d <= 3)]
    fig = go.Figure(go.Histogram(x=d, nbinsx=80, histnorm="probability density",
                                 marker=dict(color=SERIES[0], line=dict(color="#ffffff", width=1)),
                                 hovertemplate="Index %{x}<br>Density %{y:.3f}<extra></extra>"))
    fig.update_layout(xaxis_title="Pollution index", yaxis_title="Density", bargap=0.02)
    return style_fig(fig, 360)


@app.callback(Output("gen-scatter", "figure"), *FILTERS,
              Input("sc-y", "value"), Input("sc-color", "value"), Input("sc-log", "value"))
def gen_scatter(fuels, pms, states, ycol, ccol, log):
    d = filtered(fuels, pms, states).copy()
    d["_grp"], top = fold_top3(d[ccol].astype(str))
    fig = go.Figure()
    groups = top + (["Other"] if (d["_grp"] == "Other").any() else [])
    for i, g in enumerate(groups):
        s = d[d["_grp"] == g]
        fig.add_trace(go.Scattergl(
            x=s["Generation (kWh)"], y=s[ycol], mode="markers", name=g,
            marker=dict(size=8, opacity=0.75, color=SERIES[i] if g != "Other" else OTHER,
                        line=dict(color="#ffffff", width=1)),
            customdata=np.stack([s["Plant Name"], s[ccol].astype(str)], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b><br>" + ccol + ": %{customdata[1]}"
                          "<br>Generation: %{x:,.0f} kWh<br>" + TARGET_LABELS[ycol] + ": %{y:,.3f}<extra></extra>",
        ))
    axis_type = "log" if "log" in log else "linear"
    fig.update_layout(xaxis_title="Generation (kWh)", yaxis_title=TARGET_LABELS[ycol],
                      xaxis_type=axis_type, yaxis_type=axis_type,
                      title=dict(text=f"Electric generation vs. {TARGET_LABELS[ycol]}", font=dict(size=14, color=INK_2)))
    return style_fig(fig, 480)


@app.callback(Output("cat-bar", "figure"), *FILTERS, Input("bar-y", "value"), Input("bar-x", "value"))
def cat_bar(fuels, pms, states, ycol, xcol):
    d = filtered(fuels, pms, states)
    agg = d.groupby(d[xcol].astype(str))[ycol].sum().sort_values(ascending=True).tail(15)
    fig = go.Figure(go.Bar(x=agg.values, y=agg.index, orientation="h",
                           marker=dict(color=SERIES[0], cornerradius=4),
                           hovertemplate="%{y}<br>%{x:,.0f}<extra></extra>"))
    fig.update_layout(xaxis_title=f"Sum of {TARGET_LABELS.get(ycol, ycol)}", yaxis_title=None,
                      title=dict(text=f"Top {len(agg)} by total", font=dict(size=14, color=INK_2)), bargap=0.25)
    return style_fig(fig, 420)


@app.callback(Output("corr-heat", "figure"), *FILTERS)
def corr_heat(fuels, pms, states):
    d = filtered(fuels, pms, states)[NUMS]
    corr = d.corr()
    labels = [TARGET_LABELS.get(c, c) for c in corr.columns]
    # diverging blue <-> red with a neutral gray midpoint
    scale = [[0, "#ec4647"], [0.5, "#efefef"], [1, "#257de0"]]
    fig = go.Figure(go.Heatmap(z=corr.values, x=labels, y=labels, zmin=-1, zmax=1, colorscale=scale,
                               text=np.round(corr.values, 2), texttemplate="%{text}",
                               hovertemplate="%{y}<br>%{x}<br>r = %{z:.3f}<extra></extra>"))
    fig.update_xaxes(tickangle=-30)
    fig.update_yaxes(autorange="reversed")
    return style_fig(fig, 420)


@app.callback(Output("top10", "data"), Output("top10", "columns"), *FILTERS)
def top10(fuels, pms, states):
    cols = ["Plant Name", "State", "Prime Mover Name", "Aggregated Fuel Group", "Generation (kWh)",
            "Tons of CO2 Emissions", "EIA Model Estimates of SO2 Emissions (Tons)",
            "EIA Model Estimates of NOx Emissions (Tons)", "Pollution_Index_Standardized"]
    t = filtered(fuels, pms, states).nlargest(10, "Pollution_Index_Standardized")[cols].copy()
    for c in cols[4:]:
        t[c] = t[c].map(fmt)
    t = t.rename(columns=TARGET_LABELS)
    return t.to_dict("records"), [{"name": c, "id": c} for c in t.columns]


@app.callback(Output("describe", "data"), Output("describe", "columns"), *FILTERS)
def describe(fuels, pms, states):
    desc = filtered(fuels, pms, states)[NUMS].describe().T
    desc = desc.apply(lambda col: col.map(fmt))
    desc.insert(0, "Variable", [TARGET_LABELS.get(i, i) for i in desc.index])
    return desc.to_dict("records"), [{"name": c, "id": c} for c in desc.columns]


# ---------- Regression callbacks ----------
@app.callback(
    Output("m-tiles", "children"), Output("m-pred", "figure"), Output("m-resid", "figure"), Output("m-coef", "figure"),
    Input("m-target", "value"), Input("m-model", "value"), Input("m-fs", "value"), Input("m-log", "value"),
)
def run_model(target, model_key, fs_key, log):
    r = fit_model(target, model_key, fs_key)
    label = TARGET_LABELS[target]
    yt, yv, pt, pv = r["y_train"], r["y_test"], r["p_train"], r["p_test"]
    nz = int((r["coef"] != 0).sum())

    tiles = [
        stat_tile("Train R²", f"{r2_score(yt, pt):.3f}"),
        stat_tile("Test R²", f"{r2_score(yv, pv):.3f}"),
        stat_tile("Train RMSE", fmt(mean_squared_error(yt, pt) ** 0.5), label),
        stat_tile("Test RMSE", fmt(mean_squared_error(yv, pv) ** 0.5), label),
        stat_tile("Non-zero coefficients", f"{nz:,}", f"of {r['n_features']:,} features"),
    ]
    if r["alpha"] is not None:
        tiles.append(stat_tile("Chosen alpha (λ)", f"{r['alpha']:.4g}", "by cross-validation"))

    # Predicted vs actual, train | test, shared axes
    pred = make_subplots(rows=1, cols=2, shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.06,
                         subplot_titles=(f"Training  (R² = {r2_score(yt, pt):.3f})", f"Test  (R² = {r2_score(yv, pv):.3f})"))
    lo = min(yt.min(), yv.min(), pt.min(), pv.min())
    hi = max(yt.max(), yv.max(), pt.max(), pv.max())
    if "log" in log:
        pos = np.concatenate([yt, yv, pt, pv])
        lo = pos[pos > 0].min() if (pos > 0).any() else 1e-3
    for col, (y, p, name, color) in enumerate([(yt, pt, "Training", TRAIN_COLOR), (yv, pv, "Test", TEST_COLOR)], start=1):
        pred.add_trace(go.Scattergl(x=y, y=p, mode="markers", name=name,
                                    marker=dict(size=8, color=color, opacity=0.6, line=dict(color="#ffffff", width=1)),
                                    hovertemplate="Actual %{x:,.3f}<br>Predicted %{y:,.3f}<extra>" + name + "</extra>"),
                       row=1, col=col)
        pred.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect prediction",
                                  line=dict(color=INK_2, dash="dash", width=2), hoverinfo="skip",
                                  showlegend=(col == 1)), row=1, col=col)
    axis_type = "log" if "log" in log else "linear"
    pred.update_xaxes(title_text=f"Actual {label}", type=axis_type)
    pred.update_yaxes(title_text=f"Predicted {label}", type=axis_type, row=1, col=1)
    pred.update_yaxes(type=axis_type, row=1, col=2)

    # Residuals vs predicted, train | test
    resid = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06,
                          subplot_titles=("Training", "Test"))
    for col, (y, p, name, color) in enumerate([(yt, pt, "Training", TRAIN_COLOR), (yv, pv, "Test", TEST_COLOR)], start=1):
        resid.add_trace(go.Scattergl(x=p, y=y - p, mode="markers", name=name,
                                     marker=dict(size=8, color=color, opacity=0.6, line=dict(color="#ffffff", width=1)),
                                     hovertemplate="Predicted %{x:,.3f}<br>Residual %{y:,.3f}<extra>" + name + "</extra>"),
                        row=1, col=col)
        resid.add_hline(y=0, line=dict(color=INK_2, dash="dash", width=2), row=1, col=col)
    resid.update_xaxes(title_text=f"Predicted {label}")
    resid.update_yaxes(title_text="Residual", row=1, col=1)

    # Top coefficients by magnitude
    c = r["coef"][r["coef"] != 0]
    c = c.reindex(c.abs().sort_values(ascending=False).index)[:15][::-1]
    coef = go.Figure(go.Bar(x=c.values, y=c.index, orientation="h",
                            marker=dict(color=[POS if v >= 0 else NEG for v in c.values], cornerradius=4),
                            hovertemplate="%{y}<br>coef = %{x:,.4g}<extra></extra>"))
    coef.update_layout(xaxis_title="Coefficient", yaxis_title=None, bargap=0.25,
                       title=dict(text=f"Top {len(c)} by |coefficient|  (blue = positive, red = negative)",
                                  font=dict(size=14, color=INK_2)))
    coef.update_yaxes(tickfont=dict(size=11))

    return tiles, style_fig(pred, 460), style_fig(resid, 420), style_fig(coef, max(360, 26 * len(c) + 120))


if __name__ == "__main__":
    app.run(debug=False, port=int(os.environ.get("PORT", 8050)))
