import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from PIL import Image


spec = importlib.util.spec_from_file_location("project_main", Path(__file__).resolve().parents[1] / "main.py")
main = importlib.util.module_from_spec(spec)
spec.loader.exec_module(main)


@pytest.fixture
def config():
    return main.CONFIG.copy()


def test_load_prices_requires_matching_csvs(tmp_path, config):
    (tmp_path / "ignored.txt").write_text("not a CSV")
    config.update(historical_dir=tmp_path, historical_pattern="*.csv")

    with pytest.raises(FileNotFoundError):
        main.load_historical_prices(config)


def test_load_prices_combines_files_and_parses_dates(tmp_path, config):
    (tmp_path / "b.csv").write_text(
        "Date,SettlementPoint,Price\n2017-01-01 00:00:00,HB_B,10.5\n"
    )
    (tmp_path / "a.csv").write_text(
        "Date,SettlementPoint,Price\n2016-01-01 00:00:00,HB_A,-2.5\n"
        "2016-01-01 01:00:00,HB_A,0.0\n"
    )
    config.update(historical_dir=tmp_path, historical_pattern="*.csv")

    prices = main.load_historical_prices(config)

    assert prices.columns.tolist() == ["Date", "SettlementPoint", "Price"]
    assert prices["SettlementPoint"].tolist() == ["HB_A", "HB_A", "HB_B"]
    assert prices["Price"].tolist() == [-2.5, 0.0, 10.5]
    assert pd.api.types.is_datetime64_dtype(prices["Date"])
    assert prices["Date"].min() == pd.Timestamp("2016-01-01")
    assert prices["Date"].max() == pd.Timestamp("2017-01-01")


def test_monthly_prices_keep_nonpositive_values_and_missing_months(config):
    prices = pd.DataFrame({
        "Date": pd.to_datetime(["2016-01-01", "2016-01-02", "2016-01-03", "2016-01-01"]),
        "SettlementPoint": ["HB_A", "HB_A", "HB_A", "LZ_A"],
        "Price": [-10.0, 0.0, 40.0, -5.0],
    })
    config.update(monthly_start="2016-01", monthly_end="2016-02")

    monthly = main.compute_monthly_prices(prices, config)

    assert monthly.columns.tolist() == [
        "SettlementPoint", "SettlementType", "YearMonth", "AveragePrice_USD_per_MWh", "ObservationCount"
    ]
    assert monthly.shape == (4, 5)
    keyed = monthly.set_index(["SettlementPoint", "YearMonth"])
    january = pd.Period("2016-01", freq="M")
    assert keyed.loc[("HB_A", january), "AveragePrice_USD_per_MWh"] == 10
    assert keyed.loc[("LZ_A", january), "AveragePrice_USD_per_MWh"] == -5
    assert keyed.loc[("HB_A", january), "ObservationCount"] == 3
    assert keyed.loc[("LZ_A", january), "SettlementType"] == "Load zone"
    february = monthly.loc[monthly["YearMonth"].eq(pd.Period("2016-02", freq="M"))]
    assert february["AveragePrice_USD_per_MWh"].isna().all()
    assert february["ObservationCount"].eq(0).all()


@pytest.mark.parametrize("ddof, divisor", [(1, np.sqrt(2)), (0, 2)])
def test_hub_volatility_filters_before_lag_without_crossing_groups(config, ddof, divisor):
    records = [
        ("2015-12-31 21:00:00", "HB_A", 1),
        ("2015-12-31 22:00:00", "HB_A", 2),
        ("2015-12-31 23:00:00", "HB_A", 8),
        ("2016-01-01 00:00:00", "HB_A", 1000),
        ("2016-01-01 01:00:00", "HB_A", 0),
        ("2016-01-01 02:00:00", "HB_A", -10),
        ("2016-01-01 03:00:00", "HB_A", 2000),
        ("2016-01-01 04:00:00", "HB_A", 8000),
        ("2016-01-01 00:00:00", "HB_B", 1),
        ("2016-01-01 01:00:00", "HB_B", 3),
        ("2016-01-01 02:00:00", "HB_B", 27),
        ("2016-01-01 00:00:00", "LZ_A", 1),
        ("2016-01-01 01:00:00", "LZ_A", 1000000),
        ("2016-01-01 02:00:00", "LZ_A", 1),
        ("2016-01-01 00:00:00", "HB_EMPTY", 0),
        ("2016-01-01 01:00:00", "HB_EMPTY", -5),
    ]
    prices = pd.DataFrame(records, columns=["Date", "SettlementPoint", "Price"])
    prices["Date"] = pd.to_datetime(prices["Date"], format="%Y-%m-%d %H:%M:%S")
    prices = prices.sample(frac=1, random_state=13)
    config["volatility_ddof"] = ddof

    result = main.compute_hub_year_volatility(prices, config).set_index(["SettlementPoint", "Year"])

    assert result.index.tolist() == [("HB_A", 2015), ("HB_A", 2016), ("HB_B", 2016)]
    np.testing.assert_allclose(result["FilteredLogReturnVolatility"], [np.log(2) / divisor] * 2 + [np.log(3) / divisor])
    assert result["PositivePriceCount"].eq(3).all()
    assert result["LogReturnCount"].eq(2).all()
    assert result["GappedReturnCount"].tolist() == [0, 1, 0]


def test_maximum_selection_retains_ties_and_sorts_year_then_hub():
    volatility = pd.DataFrame({
        "SettlementPoint": ["HB_C", "HB_B", "HB_A", "HB_A", "HB_B"],
        "Year": [2016, 2016, 2017, 2016, 2017],
        "HourlyVolatility": [0.2, 0.3, 0.1, 0.3, 0.4],
    }, index=[10, 3, 8, 6, 9])
    expected = pd.DataFrame({
        "SettlementPoint": ["HB_A", "HB_B", "HB_B"],
        "Year": [2016, 2016, 2017],
        "HourlyVolatility": [0.3, 0.3, 0.4],
    })

    pd.testing.assert_frame_equal(main.select_max_volatility(volatility), expected)


def test_formatted_spot_history_maps_hour_beginning_and_preserves_dst_gap(tmp_path, config):
    columns = ["Variable", "Date", *[f"X{hour}" for hour in range(1, 25)]]
    (tmp_path / "example.csv").write_text(",".join(columns) + "\n")
    config.update(supplemental_dir=tmp_path, spot_template="example.csv")
    dates = pd.date_range("2016-03-13", periods=24, freq="h").delete(2)
    values = dates.hour.to_numpy(dtype=float)
    values[:2] = [-5, 0]
    prices = pd.concat([
        pd.DataFrame({"Date": dates, "SettlementPoint": "HB_A", "Price": values}),
        pd.DataFrame({
            "Date": pd.to_datetime(["2016-03-13 00:00:00", "2016-03-13 23:00:00"]),
            "SettlementPoint": "HB_B", "Price": [999.0, 555.0],
        }),
    ], ignore_index=True)

    formatted = main.format_spot_history(prices, config)

    assert formatted.columns.tolist() == columns
    assert formatted.shape == (2, 26)
    assert formatted["Date"].eq(pd.Timestamp("2016-03-13")).all()
    keyed = formatted.set_index("Variable")
    assert keyed.loc["HB_A", "X1"] == -5
    assert keyed.loc["HB_A", "X2"] == 0
    assert pd.isna(keyed.loc["HB_A", "X3"])
    assert keyed.loc["HB_A", "X24"] == 23
    assert keyed.loc["HB_B", "X1"] == 999
    assert keyed.loc["HB_B", "X24"] == 555
    assert formatted[columns[2:]].count().sum() == len(prices)


def test_profiles_pool_years_and_weight_hourly_means_equally(config):
    values = np.ones(24)
    values[:3] = [10, -2, 0]
    prices = pd.concat([
        pd.DataFrame({
            "Date": pd.date_range("2016-01-04", periods=24, freq="h"),
            "SettlementPoint": "HB_A", "Price": values,
        }),
        pd.DataFrame({"Date": [pd.Timestamp("2017-01-02")], "SettlementPoint": ["HB_A"], "Price": [30.0]}),
    ], ignore_index=True)

    profiles = main.compute_hourly_shape_profiles(prices, config)

    hour_columns = [f"X{hour}" for hour in range(1, 25)]
    assert profiles.columns.tolist() == ["Variable", "Month", "DayOfWeek", *hour_columns]
    assert profiles.shape == (84, 27)
    available = profiles.loc[profiles[hour_columns].notna().all(axis=1)]
    assert available[["Month", "DayOfWeek"]].to_numpy().tolist() == [[1, 1]]
    expected = np.r_[160 / 13, -16 / 13, 0, np.full(21, 8 / 13)]
    np.testing.assert_allclose(available[hour_columns].to_numpy()[0], expected, rtol=0, atol=1.3e-11)
    units = np.rint(available[hour_columns].to_numpy() * 10**12).astype(np.int64)
    assert units.sum() == 24 * 10**12
    assert profiles[hour_columns].isna().all(axis=1).sum() == 83


def test_profiles_allow_negative_mean_prices(config):
    prices = pd.DataFrame({
        "Date": pd.date_range("2016-12-01", periods=24, freq="h"),
        "SettlementPoint": "HB_A", "Price": np.r_[10.0, np.full(23, -2.0)],
    })

    profiles = main.compute_hourly_shape_profiles(prices, config)
    december_thursday = profiles.loc[profiles["Month"].eq(12) & profiles["DayOfWeek"].eq(4)].iloc[0]

    assert december_thursday["X1"] == pytest.approx(-20 / 3, abs=1.3e-11)
    assert december_thursday["X2"] == pytest.approx(4 / 3, abs=1.3e-11)


def test_profiles_reject_zero_mean_prices(config):
    prices = pd.DataFrame({
        "Date": pd.date_range("2016-01-04", periods=24, freq="h"),
        "SettlementPoint": "HB_A", "Price": np.tile([-1.0, 1.0], 12),
    })

    with pytest.raises(ValueError, match="zero"):
        main.compute_hourly_shape_profiles(prices, config)


def test_incomplete_profile_is_left_missing(config):
    prices = pd.DataFrame({"Date": [pd.Timestamp("2016-01-04")], "SettlementPoint": ["HB_A"], "Price": [10.0]})

    profiles = main.compute_hourly_shape_profiles(prices, config)

    assert profiles.shape == (84, 27)
    assert profiles[[f"X{hour}" for hour in range(1, 25)]].isna().all().all()


def test_save_csv_creates_nested_parent_without_index(tmp_path):
    path = tmp_path / "new" / "nested" / "result.csv"

    main.save_csv(pd.DataFrame({"Price": [1.5, np.nan]}), path, na_rep="NA")

    assert path.read_text().splitlines() == ["Price", "1.5", "NA"]


def test_save_figure_creates_parent_and_closes_figure(tmp_path, config):
    path = tmp_path / "new" / "nested" / "plot.png"
    config["figure_dpi"] = 100
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([1, 2], [3, 4])

    main.save_figure(fig, path, config)

    assert not plt.fignum_exists(fig.number)
    with Image.open(path) as image:
        assert image.format == "PNG"
        assert image.info["dpi"] == pytest.approx((100, 100), abs=0.01)


def test_save_figure_closes_figure_if_saving_fails(tmp_path, monkeypatch, config):
    path = tmp_path / "new" / "nested" / "plot.png"
    fig, _ = plt.subplots()

    def fail_save(*args, **kwargs):
        raise OSError("save failed")

    monkeypatch.setattr(fig, "savefig", fail_save)

    with pytest.raises(OSError, match="save failed"):
        main.save_figure(fig, path, config)

    assert path.parent.is_dir()
    assert not plt.fignum_exists(fig.number)
