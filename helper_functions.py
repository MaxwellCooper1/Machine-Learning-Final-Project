import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures, SplineTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Lasso, LassoCV, lasso_path
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV


#Main pipeline with standard feature space
def pipeline_eia(df, predictor_column, model):
    target_vars=['Fuel Consumption for Electric Generation (MMBtu)',
            'Tons of CO2 Emissions',
            'EIA Model Estimates of SO2 Emissions (Tons)',
            'EIA Model Estimates of NOx Emissions (Tons)',
            'Pollution_Index_Standardized']
    y = df[predictor_column]
    X = df.drop(columns=(target_vars))
    cats = ['State', 'Sector Group', 'Sector Code', 'Prime Mover Name', 
        'Fuel Code', 'Aggregated Fuel Group', 'NERC Region', 
        'Balancing Authority Code', 'EIA Balancing Authority Region']
    nums = ['Generation (kWh)']
    X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=6021)
    preprocess = ColumnTransformer(transformers=[
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore"), cats),
        ("numeric", StandardScaler(), nums)
    ])
    pipe = Pipeline(steps=[("preprocess", preprocess), ("model", model)])
    return  X_train, X_test, y_train, y_test, pipe.fit(X_train, y_train)



#Main pipeline with interaction feature space
def pipeline_eia_interactions(df, predictor_column, model):
    '''
    Model independent pipeline with feature space including all interaction variables

    '''
    target_vars=['Fuel Consumption for Electric Generation (MMBtu)',
            'Tons of CO2 Emissions',
            'EIA Model Estimates of SO2 Emissions (Tons)',
            'EIA Model Estimates of NOx Emissions (Tons)',
            'Pollution_Index_Standardized']
    y = df[predictor_column]
    X = df.drop(columns=(target_vars))
    cats = ['State', 'Sector Group', 'Sector Code', 'Prime Mover Name', 
        'Fuel Code', 'Aggregated Fuel Group', 'NERC Region', 
        'Balancing Authority Code', 'EIA Balancing Authority Region']
    nums = ['Generation (kWh)']
    X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=6021)
    preprocess = ColumnTransformer(transformers=[
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore"), cats),
        ("numeric", StandardScaler(), nums)
    ])
    pipe = Pipeline(steps=[("preprocess", preprocess), ("interactions", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)), ("model", model)])
    return  X_train, X_test, y_train, y_test, pipe.fit(X_train, y_train)



#pipeline for spines with standard feature space
def pipeline_eia_spline(df, predictor_column, model, n_knots=5, degree=3):
    '''
    Creates a cubic spline with standard feature space with 5 knots
    
    '''
    target_vars=['Fuel Consumption for Electric Generation (MMBtu)',
            'Tons of CO2 Emissions',
            'EIA Model Estimates of SO2 Emissions (Tons)',
            'EIA Model Estimates of NOx Emissions (Tons)',
            'Pollution_Index_Standardized']
    y = df[predictor_column]
    X = df.drop(columns=(target_vars))
    cats = ['State', 'Sector Group', 'Sector Code', 'Prime Mover Name',
        'Fuel Code', 'Aggregated Fuel Group', 'NERC Region',
        'Balancing Authority Code', 'EIA Balancing Authority Region']
    nums = ['Generation (kWh)']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=6021)

    spline = Pipeline(steps=[
        ("scale", StandardScaler()),
        ("spline", SplineTransformer(n_knots=n_knots, degree=degree,
                                     knots="quantile", extrapolation="linear"))
    ])
    preprocess = ColumnTransformer(transformers=[
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore"), cats),
        ("numeric", spline, nums)
    ])
    pipe = Pipeline(steps=[("preprocess", preprocess), ("model", model)])
    return X_train, X_test, y_train, y_test, pipe.fit(X_train, y_train)




def fit_and_store(name, target, pipeline_fn):
    '''
    Results Storing Function:

    This is a function that fits and saves outputs of each regression. 
    The point is so we can modify the plots without running into problems with the variable names, 
    which are all the same for each regression. 
    Feel free to use this if you find yourself having to rerun the regressions over and over to tinker with the plots, 
    as this function will save you from doing that. 
    '''
    X_train, X_test, y_train, y_test, pipe = pipeline_fn(df, target, LassoCV(cv=5, random_state=1))
    results[name] = {
        "pipe": pipe,
        "y_train": y_train, "y_test": y_test,
        "y_train_pred": pipe.predict(X_train),
        "y_test_pred":  pipe.predict(X_test),
    }
    return results[name]

#fit_and_store("Fuel Consumption", 'Fuel Consumption for Electric Generation (MMBtu)', pipeline_eia_interactions)
#fit_and_store("NOx", 'EIA Model Estimates of NOx Emissions (Tons)', pipeline_eia_interactions)
#fit_and_store("SO2", 'EIA Model Estimates of SO2 Emissions (Tons)', pipeline_eia)



def plot_pred_vs_actual(name, log_scale=False, **scatter_kw):
    r = results[name]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
    for ax, y_true, y_pred, split in [
        (axes[0], r["y_train"], r["y_train_pred"], "Training"),
        (axes[1], r["y_test"],  r["y_test_pred"],  "Test"),
    ]:
        ax.scatter(y_true, y_pred, alpha=0.6, **scatter_kw)
        lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        ax.plot(lims, lims, "k--", lw=1, label="perfect prediction")
        ax.set(title=f"{name} – {split}  (R² = {r2_score(y_true, y_pred):.3f})",
               xlabel="Actual", ylabel="Predicted")
        if log_scale:
            ax.set_xscale("log"); ax.set_yscale("log")
        ax.legend()
    plt.tight_layout()
    plt.show()