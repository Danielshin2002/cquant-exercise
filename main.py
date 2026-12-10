"""Historical power-price analysis and cQuant exports: Tasks 1-7 and bonuses."""

from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

CONFIG = {
    "historical_dir": Path("data/historicalPriceData"),
    "historical_pattern": "*.csv",
    "date_format": "%Y-%m-%d %H:%M:%S",
    "monthly_start": "2016-01",
    "monthly_end": "2019-12",
    "supplemental_dir": Path("data/supplementalMaterials"),
    "spot_template": "Spot_PJM_Node.csv",
    "formatted_spot_subdir": "formattedSpotHistory",
    "spot_filename": "spot_{settlement_point}.csv",
    "spot_date_format": "%Y-%m-%d",
    "spot_na_rep": "NA",
    "hourly_profile_subdir": "hourlyShapeProfiles",
    "hourly_profile_filename": "profile_{settlement_point}.csv",
    "profile_decimal_places": 12,
    "profile_na_rep": "NA",
    "output_dir": Path("output"),
    "monthly_csv": "AveragePriceByMonth.csv",
    "volatility_csv": "HourlyVolatilityByYear.csv",
    "max_volatility_csv": "MaxVolatilityByYear.csv",
    "volatility_ddof": 1,
    "figure_dpi": 300,
    "volatility_heatmap_png": "SettlementHubVolatilityHeatmap.png",
    "volatility_rankings_png": "SettlementHubVolatilityByYear.png",
    "volatility_heatmap_size": (10, 6.5),
    "volatility_rankings_size": (14, 9),
    "volatility_scale_step": 0.1,
    "volatility_annotation_format": ".4f",
    "volatility_heatmap_cmap": "viridis",
    "volatility_hub_cmap": "tab10",
    "volatility_missing_color": "#e5e7eb",
    "monthly_plot_size": (16, 7),
    "plot_date_format": "%Y-%m-%d",
    "monthly_plots": {
        "Hub": {
            "title": "Settlement Hubs: Monthly Average Prices",
            "filename": "SettlementHubAveragePriceByMonth.png",
        },
        "Load zone": {
            "title": "Load Zones: Monthly Average Prices",
            "filename": "LoadZoneAveragePriceByMonth.png",
        },
    },
}

def load_historical_prices(config):
    """Task 1: retain all location-specific prices and explicitly parse source timestamps."""
    historical_files = sorted(config["historical_dir"].glob(config["historical_pattern"]))
    if not historical_files:
        raise FileNotFoundError(
            f"No CSV files matching {config['historical_pattern']!r} in {config['historical_dir']}"
        )
    prices = pd.concat([pd.read_csv(path) for path in historical_files], ignore_index=True)
    prices["Date"] = pd.to_datetime(prices["Date"], format=config["date_format"])
    return prices


def inspect_timestamps(prices):
    """Inspect location-timestamp duplicates and 23/25-hour days before grouping or lagging.

    Source labels are timezone-naive. The supplied data has 56 spring-forward
    location-days and no identified fall-back duplicates; do not invent elapsed hours.
    """
    duplicate_keys = prices.duplicated(["SettlementPoint", "Date"]).sum()
    daily_counts = prices.groupby(["SettlementPoint", prices["Date"].dt.normalize()]).size()
    day_length_counts = daily_counts.value_counts().sort_index()
    unusual_days = (
        daily_counts.loc[daily_counts.ne(24)].rename("observations").reset_index()
        .groupby("Date").agg(
            locations=("SettlementPoint", "nunique"),
            observations_per_location=("observations", "unique"),
        )
    )
    return {
        "duplicate_keys": duplicate_keys,
        "day_length_counts": day_length_counts,
        "unusual_days": unusual_days,
    }


def compute_monthly_prices(prices, config):
    """Task 2: average every available price, including zero and negative values.

    Keep all configured months; absent months remain NaN with zero observations.
    HB_PAN begins April 6, 2019, so its April mean represents a partial month.
    """
    year_months = pd.period_range(config["monthly_start"], config["monthly_end"], freq="M")
    monthly_index = pd.MultiIndex.from_product(
        [sorted(prices["SettlementPoint"].unique()), year_months],
        names=["SettlementPoint", "YearMonth"],
    )
    monthly_prices = (
        prices.assign(YearMonth=prices["Date"].dt.to_period("M"))
        .groupby(["SettlementPoint", "YearMonth"])
        .agg(AveragePrice_USD_per_MWh=("Price", "mean"), ObservationCount=("Price", "size"))
        .reindex(monthly_index)
        .reset_index()
    )
    monthly_prices["ObservationCount"] = monthly_prices["ObservationCount"].fillna(0).astype(int)
    monthly_prices.insert(
        1, "SettlementType", monthly_prices["SettlementPoint"].str[:3].map({"HB_": "Hub", "LZ_": "Load zone"})
    )
    return monthly_prices


def monthly_price_export(monthly_prices):
    """Task 3: expose the required four columns without rounding prices ($/MWh)."""
    return pd.DataFrame({
        "SettlementPoint": monthly_prices["SettlementPoint"],
        "Year": monthly_prices["YearMonth"].dt.year,
        "Month": monthly_prices["YearMonth"].dt.month,
        "AveragePrice": monthly_prices["AveragePrice_USD_per_MWh"],
    })


def compute_hub_year_volatility(prices, config):
    """Task 4: positive-price log-return standard deviation within each hub-year.

    Filter before lagging, retaining returns across filtered gaps and spring clock
    changes. This is the exercise's filtered-series metric, not exact elapsed-hour
    volatility. It is unitless and unannualized; sqrt(8760) is not applied.
    """
    hub_prices = prices.loc[prices["SettlementPoint"].str.startswith("HB_")].sort_values(
        ["SettlementPoint", "Date"]
    ).copy()
    hub_prices["Year"] = hub_prices["Date"].dt.year
    positive_hub_prices = hub_prices.loc[hub_prices["Price"].gt(0)].copy()
    hub_year_groups = positive_hub_prices.groupby(["SettlementPoint", "Year"])
    positive_hub_prices["FilteredLogReturn"] = np.log(
        positive_hub_prices["Price"] / hub_year_groups["Price"].shift(1)
    )
    positive_hub_prices["HoursSincePreviousPrice"] = (
        hub_year_groups["Date"].diff().dt.total_seconds().div(3600)
    )
    positive_hub_prices["GappedReturn"] = positive_hub_prices["HoursSincePreviousPrice"].gt(1)
    return_groups = positive_hub_prices.groupby(["SettlementPoint", "Year"])
    return return_groups["FilteredLogReturn"].std(
        ddof=config["volatility_ddof"]
    ).rename("FilteredLogReturnVolatility").to_frame().join(
        return_groups.agg(
            PositivePriceCount=("Price", "size"),
            LogReturnCount=("FilteredLogReturn", "count"),
            GappedReturnCount=("GappedReturn", "sum"),
        )
    ).reset_index()


def hourly_volatility_export(hub_year_volatility):
    """Task 5: retain the case-sensitive export schema and unrounded volatility."""
    return hub_year_volatility[
        ["SettlementPoint", "Year", "FilteredLogReturnVolatility"]
    ].rename(columns={"FilteredLogReturnVolatility": "HourlyVolatility"})


def select_max_volatility(hourly_volatility_by_year):
    """Task 6: retain every exact tie for each year's highest available hub volatility."""
    yearly_max_volatility = hourly_volatility_by_year.groupby("Year")["HourlyVolatility"].transform("max")
    return hourly_volatility_by_year.loc[
        hourly_volatility_by_year["HourlyVolatility"].eq(yearly_max_volatility)
    ].sort_values(["Year", "SettlementPoint"]).reset_index(drop=True)


def format_spot_history(prices, config):
    """Task 7: pivot hour-beginning prices to the example's Variable, Date, X1-X24 schema.

    Midnight maps to X1 and 23:00 to X24 on the same date. Preserve signed prices,
    observed days, and missing spring-forward X3 slots; do not aggregate duplicates.
    """
    spot_columns = pd.read_csv(
        config["supplemental_dir"] / config["spot_template"], nrows=0
    ).columns.tolist()
    return (
        prices.rename(columns={"SettlementPoint": "Variable"})
        .assign(Date=prices["Date"].dt.normalize(), Hour="X" + (prices["Date"].dt.hour + 1).astype(str))
        .pivot(index=["Variable", "Date"], columns="Hour", values="Price")
        .reindex(columns=spot_columns[2:])
        .rename_axis(columns=None)
        .reset_index()
        .sort_values(["Variable", "Date"], ignore_index=True)
    )


def save_csv(frame, path, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, **kwargs)


def save_figure(fig, path, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(path, dpi=config["figure_dpi"], bbox_inches="tight")
    finally:
        plt.close(fig)


def export_spot_history(formatted_spot_history, config):
    formatted_spot_dir = config["output_dir"] / config["formatted_spot_subdir"]
    for settlement_point, spot_history in formatted_spot_history.groupby("Variable", sort=True):
        spot_path = formatted_spot_dir / config["spot_filename"].format(settlement_point=settlement_point)
        save_csv(
            spot_history, spot_path, date_format=config["spot_date_format"], na_rep=config["spot_na_rep"]
        )


def plot_monthly_prices(monthly_prices, config):
    """Bonus: compare hubs and load zones on chronological month-start price curves.

    Staggered markers distinguish overlapping curves. HB_PAN's missing months
    remain gaps, and its April 2019 point averages only the available observations.
    """
    monthly_plot_data = monthly_prices.assign(
        Date=monthly_prices["YearMonth"].dt.to_timestamp(how="start")
    ).sort_values(["Date", "SettlementPoint"], ignore_index=True)
    plot_colors = plt.get_cmap("tab10").colors
    plot_markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    for settlement_type, plot_spec in config["monthly_plots"].items():
        plot_values = monthly_plot_data.loc[monthly_plot_data["SettlementType"].eq(settlement_type)].pivot(
            index="Date", columns="SettlementPoint", values="AveragePrice_USD_per_MWh"
        ).sort_index()
        fig, ax = plt.subplots(figsize=config["monthly_plot_size"], layout="constrained")
        for color_index, settlement_point in enumerate(plot_values.columns):
            ax.plot(
                plot_values.index, plot_values[settlement_point], label=settlement_point,
                color=plot_colors[color_index], linewidth=1.6, marker=plot_markers[color_index],
                markersize=4.5, markevery=(color_index, len(plot_values.columns)),
            )
        ax.set(
            title=plot_spec["title"], xlabel="Month (first day)",
            ylabel="Monthly average price ($/MWh)",
            xlim=(plot_values.index.min() - pd.Timedelta(days=10), plot_values.index.max() + pd.Timedelta(days=10)),
        )
        ax.title.set_fontsize(15)
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter(config["plot_date_format"]))
        ax.tick_params(axis="x", labelrotation=90, labelsize=8)
        ax.grid(axis="y", color="#dce1e7", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(title="Settlement point", loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        save_figure(fig, config["output_dir"] / plot_spec["filename"], config)


def plot_hub_volatility(hourly_volatility_by_year, config):
    """Bonus open-ended comparison: show values in a heatmap and magnitudes in annual rankings.

    A shared zero-based scale permits comparisons across years; annotations resolve
    closely matched hubs. Gray cells show missing data, while outlines identify all
    annual winners. Keep hub colors consistent with the price curves and identify
    HB_PAN's partial-year coverage rather than implying four complete years.
    """
    volatility_matrix = hourly_volatility_by_year.pivot(
        index="SettlementPoint", columns="Year", values="HourlyVolatility"
    ).sort_index().sort_index(axis=1)
    volatility_scale_max = (
        np.ceil(hourly_volatility_by_year["HourlyVolatility"].max() / config["volatility_scale_step"])
        * config["volatility_scale_step"]
    )
    volatility_ticks = np.arange(
        0, volatility_scale_max + config["volatility_scale_step"] / 2, config["volatility_scale_step"]
    )
    hub_plot_colors = dict(zip(volatility_matrix.index, plt.get_cmap(config["volatility_hub_cmap"]).colors))
    volatility_axis_label = "Hourly log-return volatility\n(standard deviation, unitless)"
    volatility_caption = (
        f"Sample standard deviation of filtered positive-price log returns (ddof={config['volatility_ddof']}); unannualized."
    )
    volatility_coverage_note = "HB_PAN: April 6-December 31, 2019 only."

    volatility_heatmap_fig, volatility_heatmap_ax = plt.subplots(figsize=config["volatility_heatmap_size"])
    volatility_heatmap_fig.subplots_adjust(left=0.17, right=0.94, top=0.81, bottom=0.18)
    volatility_heatmap_fig.suptitle(
        "Hourly Volatility Across Settlement Hubs", x=0.17, y=0.97, ha="left", fontsize=17, fontweight="bold"
    )
    volatility_heatmap_fig.text(0.17, 0.90, volatility_caption, fontsize=9, color="#374151")
    volatility_heatmap_ax.set_facecolor(config["volatility_missing_color"])
    sns.heatmap(
        volatility_matrix, ax=volatility_heatmap_ax, cmap=config["volatility_heatmap_cmap"],
        vmin=0, vmax=volatility_scale_max, annot=True, fmt=config["volatility_annotation_format"],
        annot_kws={"fontsize": 11}, linewidths=0.8, linecolor="white",
        cbar_kws={"label": volatility_axis_label, "ticks": volatility_ticks},
    )
    for row, column in np.argwhere(volatility_matrix.isna().to_numpy()):
        volatility_heatmap_ax.text(
            column + 0.5, row + 0.5, "N/A", ha="center", va="center", color="#4b5563", fontsize=11
        )
    volatility_heatmap_ax.set(xlabel="Historical year", ylabel="Settlement hub")
    volatility_heatmap_ax.tick_params(axis="both", labelrotation=0)
    volatility_heatmap_fig.text(
        0.17, 0.05, volatility_coverage_note + "  Gray cells: no observations.", fontsize=9, color="#374151"
    )
    save_figure(volatility_heatmap_fig, config["output_dir"] / config["volatility_heatmap_png"], config)

    volatility_rankings_fig, volatility_rankings_axes = plt.subplots(
        2, 2, figsize=config["volatility_rankings_size"], sharex=True
    )
    volatility_rankings_fig.subplots_adjust(left=0.12, right=0.97, top=0.82, bottom=0.18, wspace=0.40, hspace=0.45)
    volatility_rankings_fig.suptitle(
        "Settlement Hub Volatility: Annual Rankings", x=0.12, y=0.97, ha="left", fontsize=18, fontweight="bold"
    )
    volatility_rankings_fig.text(0.12, 0.92, volatility_caption, fontsize=10, color="#374151")
    for year, ax in zip(volatility_matrix.columns, volatility_rankings_axes.flat):
        annual_values = hourly_volatility_by_year.loc[hourly_volatility_by_year["Year"].eq(year)].sort_values(
            ["HourlyVolatility", "SettlementPoint"], ascending=[False, True]
        )
        annual_maximum = annual_values["HourlyVolatility"].eq(annual_values["HourlyVolatility"].max())
        bars = ax.barh(
            annual_values["SettlementPoint"], annual_values["HourlyVolatility"], height=0.65,
            color=annual_values["SettlementPoint"].map(hub_plot_colors).tolist(),
            edgecolor=np.where(annual_maximum, "#111827", "none"), linewidth=np.where(annual_maximum, 2, 0),
        )
        ax.bar_label(bars, fmt="%" + config["volatility_annotation_format"], padding=4, fontsize=10)
        ax.invert_yaxis()
        ax.set(title=str(year), ylabel="Settlement hub", xlim=(0, volatility_scale_max), xticks=volatility_ticks)
        ax.title.set_fontsize(13)
        ax.title.set_fontweight("bold")
        ax.tick_params(axis="x", labelbottom=True)
        ax.grid(axis="x", color="#e5e7eb", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    volatility_rankings_fig.supxlabel(volatility_axis_label, y=0.08, fontsize=11)
    volatility_rankings_fig.text(
        0.12, 0.025, "Outlined bars: highest volatility in each year.  " + volatility_coverage_note,
        fontsize=10, color="#374151",
    )
    save_figure(volatility_rankings_fig, config["output_dir"] / config["volatility_rankings_png"], config)


def compute_hourly_shape_profiles(prices, config):
    """Bonus: pool years into month/weekday/hour means, retaining all signed prices.

    Divide by the unweighted mean of the 24 hourly means, even when DST changes
    observation counts. Monday=1, Sunday=7, and hour-beginning midnight is X1.
    Missing profiles stay NA; a zero denominator raises and a negative one is valid.
    These are descriptive historical shapes, not lagged forecasting features.
    """
    profile_hour_columns = [f"X{hour}" for hour in range(1, 25)]
    profile_index = pd.MultiIndex.from_product(
        [sorted(prices["SettlementPoint"].unique()), range(1, 13), range(1, 8)],
        names=["SettlementPoint", "Month", "DayOfWeek"],
    )
    profile_hourly_stats = (
        prices.assign(
            Month=prices["Date"].dt.month,
            DayOfWeek=prices["Date"].dt.day_of_week + 1,
            Hour=prices["Date"].dt.hour + 1,
        )
        .groupby(["SettlementPoint", "Month", "DayOfWeek", "Hour"])["Price"]
        .agg(MeanPrice="mean", ObservationCount="size")
    )
    profile_hourly_means = profile_hourly_stats["MeanPrice"].unstack("Hour").reindex(
        index=profile_index, columns=range(1, 25)
    )
    profile_hourly_means.columns = profile_hour_columns
    profile_denominators = profile_hourly_means.mean(axis=1, skipna=False)
    if profile_denominators.eq(0).any():
        raise ValueError("Cannot normalize a profile whose 24-hour mean price is zero.")
    raw_hourly_profiles = profile_hourly_means.div(profile_denominators, axis=0)
    complete_profiles = raw_hourly_profiles.notna().all(axis=1)

    # Balance decimal rounding in the largest factor: exported values sum exactly to 24.
    # Binary floating-point means can still differ from one in their last bit.
    profile_scale = 10 ** config["profile_decimal_places"]
    profile_units = np.rint(raw_hourly_profiles.loc[complete_profiles].to_numpy() * profile_scale).astype(np.int64)
    profile_rounding_remainder = len(profile_hour_columns) * profile_scale - profile_units.sum(axis=1)
    profile_units[np.arange(len(profile_units)), np.abs(profile_units).argmax(axis=1)] += profile_rounding_remainder
    normalized_hourly_profiles = raw_hourly_profiles.copy()
    normalized_hourly_profiles.loc[complete_profiles, :] = profile_units / profile_scale
    # HB_PAN has 21 unavailable Jan-Mar profiles; retain NA rather than imputing ones.
    return normalized_hourly_profiles.rename_axis(index={"SettlementPoint": "Variable"}).reset_index()


def export_hourly_shape_profiles(hourly_shape_profiles, config):
    hourly_profile_dir = config["output_dir"] / config["hourly_profile_subdir"]
    for settlement_point, shape_profiles in hourly_shape_profiles.groupby("Variable", sort=True):
        profile_path = hourly_profile_dir / config["hourly_profile_filename"].format(settlement_point=settlement_point)
        save_csv(
            shape_profiles, profile_path, na_rep=config["profile_na_rep"],
            float_format=f"%.{config['profile_decimal_places']}f",
        )


def main():
    plt.rcParams.update({"savefig.dpi": CONFIG["figure_dpi"], "savefig.bbox": "tight"})
    prices = load_historical_prices(CONFIG)
    inspect_timestamps(prices)
    monthly_prices = compute_monthly_prices(prices, CONFIG)
    average_price_by_month = monthly_price_export(monthly_prices)
    save_csv(average_price_by_month, CONFIG["output_dir"] / CONFIG["monthly_csv"], na_rep="")

    hub_year_volatility = compute_hub_year_volatility(prices, CONFIG)
    hourly_volatility_by_year = hourly_volatility_export(hub_year_volatility)
    save_csv(hourly_volatility_by_year, CONFIG["output_dir"] / CONFIG["volatility_csv"])
    max_volatility_by_year = select_max_volatility(hourly_volatility_by_year)
    save_csv(max_volatility_by_year, CONFIG["output_dir"] / CONFIG["max_volatility_csv"])

    formatted_spot_history = format_spot_history(prices, CONFIG)
    export_spot_history(formatted_spot_history, CONFIG)
    plot_monthly_prices(monthly_prices, CONFIG)
    plot_hub_volatility(hourly_volatility_by_year, CONFIG)
    hourly_shape_profiles = compute_hourly_shape_profiles(prices, CONFIG)
    export_hourly_shape_profiles(hourly_shape_profiles, CONFIG)


if __name__ == "__main__":
    main()
