"""
Train and evaluate fouling-resistance regression models.
Run: python train_model.py
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "heat_exchanger_data_clean_10000.csv"
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
FEATURES = ["Operating_Hours", "Hot_Inlet_Temp", "Hot_Outlet_Temp",
            "Cold_Inlet_Temp", "Cold_Outlet_Temp", "Mass_Flow_Rate",
            "Pressure_Drop_kPa"]
TARGET = "Fouling_Resistance"

df = pd.read_csv(DATA).sort_values("Timestamp").reset_index(drop=True)
X, y = df[FEATURES], df[TARGET]
n = len(df)
a, b = int(n * .70), int(n * .85)
X_train, y_train = X.iloc[:a], y.iloc[:a]
X_val, y_val = X.iloc[a:b], y.iloc[a:b]
X_test, y_test = X.iloc[b:], y.iloc[b:]

models = {
    "Linear Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),
    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeRegressor(random_state=42, max_depth=8, min_samples_leaf=5))
    ]),
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(n_estimators=250, random_state=42,
                                        n_jobs=-1, min_samples_leaf=2))
    ])
}

# Tune a Random Forest using only the training portion and time-aware folds.
search = RandomizedSearchCV(
    estimator=Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(random_state=42, n_jobs=-1))
    ]),
    param_distributions={
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 6, 10, 16],
        "model__min_samples_leaf": [1, 2, 4, 6],
        "model__max_features": [0.7, 1.0]
    },
    n_iter=8, cv=TimeSeriesSplit(n_splits=3),
    scoring="neg_mean_absolute_error", random_state=42, n_jobs=-1
)
search.fit(X_train, y_train)
models["Tuned Random Forest"] = search.best_estimator_

comparison = []
for name, model in models.items():
    if name != "Tuned Random Forest":
        model.fit(X_train, y_train)
    p = model.predict(X_val)
    comparison.append({
        "model": name,
        "MAE": float(mean_absolute_error(y_val, p)),
        "RMSE": float(mean_squared_error(y_val, p) ** .5),
        "R2": float(r2_score(y_val, p))
    })

selected_name = min(comparison, key=lambda row: row["RMSE"])["model"]
selected = models[selected_name]
test_prediction = selected.predict(X_test)
test_metrics = {
    "MAE": float(mean_absolute_error(y_test, test_prediction)),
    "RMSE": float(mean_squared_error(y_test, test_prediction) ** .5),
    "R2": float(r2_score(y_test, test_prediction))
}
permutation = permutation_importance(
    selected, X_test, y_test, n_repeats=8, random_state=42,
    scoring="neg_mean_absolute_error"
)
importance = sorted(
    [{"feature": f, "importance": float(max(0, v))}
     for f, v in zip(FEATURES, permutation.importances_mean)],
    key=lambda item: item["importance"], reverse=True
)
# Refit on train + validation only. The test set remains held out.
selected.fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))
joblib.dump(selected, ARTIFACTS / "fouling_model.joblib")
result = {
    "selected_model": selected_name,
    "validation_comparison": comparison,
    "test_metrics": test_metrics,
    "feature_importance": importance,
    "dataset": {
        "rows": len(df), "columns": len(df.columns), "features": FEATURES,
        "target": TARGET, "train_rows": len(X_train),
        "validation_rows": len(X_val), "test_rows": len(X_test)
    },
    "tuning": {"method": "RandomizedSearchCV with TimeSeriesSplit",
               "best_parameters": search.best_params_},
    "notes": [
        "Chronological 70/15/15 split to respect time-ordered records.",
        "Overall_U, Heat_Duty_kW, Effectiveness and Maintenance_Required were excluded to reduce target leakage risk.",
        "The supplied data has one Mass_Flow_Rate column, not separate hot- and cold-side flow rates.",
        "Metrics describe performance on this supplied dataset; they do not establish real-plant validity."
    ]
}
(ARTIFACTS / "metrics.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
