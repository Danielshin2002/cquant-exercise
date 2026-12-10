# ERCOT Historical Spot Price Analysis

## Run

Requires Python 3.10+ with `pandas`, `numpy`, and `matplotlib`.

```bash
uv sync
uv run python main.py
```

*(Optional interactive viewer: `python price_explorer.py`)*

## Outputs (`output/`)

- `AveragePriceByMonth.csv` — Monthly mean prices ($/MWh) for all 15 settlement points from Jan 2016 through Dec 2019.
- `HourlyVolatilityByYear.csv` — Unannualized hourly log-return volatility (`ddof=1`) by settlement hub (`HB_`) and year.
- `MaxVolatilityByYear.csv` — Hub with the highest hourly volatility in each year.
- `formattedSpotHistory/spot_<SettlementPoint>.csv` — Daily wide-format spot prices (`Variable`, `Date`, `X1`–`X24`) matching the `supplementalMaterials` schema.
- `hourlyShapeProfiles/profile_<SettlementPoint>.csv` — Normalized 24-hour shape profiles (`mean = 1.0`) across all 12 × 7 month/day-of-week combinations.
- `*.png` — Monthly price curves, hub volatility comparisons, and exploratory charts.

## Notes on Methodology

- **Partial `HB_PAN` history:** `HB_PAN` starts on April 6, 2019. Prior months in `AveragePriceByMonth.csv` are left blank, and Jan–Mar profiles in `profile_HB_PAN.csv` are written as `NA` rather than imputed.
- **Zero and negative prices:** Included in monthly averages, formatted spot files, and shape profiles; excluded (`Price > 0`) before computing log returns for volatility.
- **Volatility:** Sample standard deviation (`ddof=1`) of consecutive positive-price log returns within each hub-year, unannualized.
- **Timestamps & DST:** Source timestamps are hour-beginning (`00:00` → `X1`, `23:00` → `X24`). Missing spring-forward `02:00` hours are encoded as `NA` in `X3`.