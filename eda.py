"""Exploratory data analysis for the supplied heat-exchanger dataset.
Run: python eda.py
"""
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "data" / "heat_exchanger_data_clean_10000.csv")
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
numeric = df.select_dtypes(include="number")
summary = {
    "rows": int(df.shape[0]),
    "columns": int(df.shape[1]),
    "missing_values_by_column": {k: int(v) for k, v in df.isna().sum().items()},
    "duplicate_rows": int(df.duplicated().sum()),
    "data_types": {k: str(v) for k, v in df.dtypes.items()},
    "descriptive_statistics": numeric.describe().round(6).to_dict()
}
(ROOT / "docs" / "eda_summary.json").write_text(json.dumps(summary, indent=2))

for col in ["Operating_Hours", "Hot_Inlet_Temp", "Pressure_Drop_kPa", "Fouling_Resistance"]:
    fig, ax = plt.subplots()
    numeric[col].hist(ax=ax, bins=35)
    ax.set_title(f"Distribution of {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    fig.savefig(OUT / f"{col.lower()}_histogram.png", dpi=140)
    plt.close(fig)

fig, ax = plt.subplots()
numeric["Fouling_Resistance"].plot(kind="line", ax=ax, linewidth=0.8)
ax.set_title("Fouling resistance across ordered records")
ax.set_xlabel("Record index (timestamp order)")
ax.set_ylabel("Fouling resistance (m²·K/W)")
fig.tight_layout()
fig.savefig(OUT / "fouling_resistance_over_time.png", dpi=140)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 7))
corr = numeric.corr()
im = ax.imshow(corr, aspect="auto")
ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=90)
ax.set_yticks(range(len(corr.columns)), corr.columns)
ax.set_title("Numeric feature correlation matrix")
fig.colorbar(im, ax=ax)
fig.tight_layout()
fig.savefig(OUT / "correlation_heatmap.png", dpi=140)
plt.close(fig)
print(f"EDA outputs saved in {OUT}")
