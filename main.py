from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CONFIG = {
    "historical_dir": Path("data/historicalPriceData"),
    "historical_pattern": "*.csv",
    "date_format": "%Y-%m-%d %H:%M:%S",
    "supplemental_dir": Path("data/supplementalMaterials"),
    "output_dir": Path("output"),
    "figure_dpi": 300,
}





# %%

historical_files = sorted(CONFIG["historical_dir"].glob(CONFIG["historical_pattern"]))
prices = pd.concat([pd.read_csv(path) for path in historical_files], ignore_index=True)
prices["Date"] = pd.to_datetime(prices["Date"], format=CONFIG["date_format"])

print(f"Files: {len(historical_files)} | Shape: {prices.shape}")
print(f"Dates: {prices['Date'].min()} to {prices['Date'].max()}")
print(f"Locations: {prices['SettlementPoint'].nunique()} | Nulls: {prices.isna().sum().to_dict()}")
prices.head()
# %%
