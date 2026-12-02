# Project implementation notes

## Dataset profile
- Rows: 10,000
- Columns: 13
- Target: `Fouling_Resistance` (m²·K/W)
- Missing values: 0
- Duplicate rows: 0
- Time span: 2025-01-01 00:00:00 to 2026-02-21 15:00:00

## Selected input variables
- `Operating_Hours`
- `Hot_Inlet_Temp`
- `Hot_Outlet_Temp`
- `Cold_Inlet_Temp`
- `Cold_Outlet_Temp`
- `Mass_Flow_Rate`
- `Pressure_Drop_kPa`

## Validation comparison
- Linear Regression: MAE=1.52139e-06, RMSE=1.93652e-06, R²=0.99204
- Decision Tree: MAE=1.73984e-06, RMSE=2.20193e-06, R²=0.98970
- Random Forest: MAE=1.61312e-06, RMSE=2.03725e-06, R²=0.99119

## Held-out test performance
- MAE: 1.5045829e-06
- RMSE: 1.8665354e-06
- R²: 0.992625

## Selected model
Linear Regression, selected by lowest validation RMSE.

## Interpretation
Permutation importance ranks the variables by the increase in prediction error after shuffling each variable. Importance is dataset-dependent and should not be interpreted as proof of causation.
