"""Explore ERCOT day-ahead, hour-beginning settlement prices with a Tk desktop UI.

Run `python price_explorer.py` from the project's Python environment. Data and
exports are located relative to this file. Task CSVs are optional. The raw
history supplies coverage, hourly KPIs, matched-hour basis and tail statistics.

Negative settlements can occur when wind production meets transmission limits.
They matter to a generator's realized price, even though a logarithmic return
cannot include them. Task 4 filters to positive prices within each point-year
before lagging. Dollar changes retain both signs and measure the size of moves
into and out of price spikes such as those in summer 2019. All volatilities are
sample standard deviations (ddof=1), unannualized. The usual annualization
factors are sqrt(8760) for hourly data and sqrt(252) for daily data.
"""

import calendar
from dataclasses import dataclass
from pathlib import Path
import tkinter as tk
from tkinter import font as tkfont, messagebox, ttk

import matplotlib.dates as mdates
from matplotlib import colormaps
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "historicalPriceData"
OUTPUT_DIR = ROOT / "output"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
HOURS = range(24)
PROFILE_COLUMNS = [f"X{hour + 1}" for hour in HOURS]
WEEKDAYS = tuple(calendar.day_name)
PAN_COVERAGE = "HB_PAN history begins on 6 Apr 2019."
INK, MUTED, ACCENT = "#162f40", "#4b6270", "#086c70"
GRID, MISSING = "#dce5e8", "#d6dce0"


def read_prices(directory):
    """Audit the source clock before forming a signed price matrix in $/MWh.

    ERCOT files carry local clock labels without a UTC offset. Keep the 23-hour
    spring days as supplied. If a local hour occurs twice, match first with
    first and second with second across points, in source order. Both delivery
    observations then survive sorting, monthly means and duration curves.
    """
    paths = sorted(directory.glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No historical price CSVs found in {directory}")
    raw = pd.concat(
        [pd.read_csv(path, usecols=["Date", "SettlementPoint", "Price"]) for path in paths],
        ignore_index=True,
    )
    raw["Date"] = pd.to_datetime(raw["Date"], format=DATE_FORMAT)
    dates = raw["Date"]
    daily = raw.groupby(["SettlementPoint", dates.dt.normalize()], sort=False).size()
    occurrence = raw.groupby(["Date", "SettlementPoint"], sort=False).cumcount()
    print(f"Raw {raw.shape} | {dates.min()} to {dates.max()} | null prices: {raw.Price.isna().sum()}")
    print(f"Duplicate point-hours: {occurrence.gt(0).sum()} | "
          f"23-hour point-days: {daily.eq(23).sum()} | 25-hour point-days: {daily.eq(25).sum()}")
    wide = raw.assign(Occurrence=occurrence).pivot(
        index=["Date", "Occurrence"], columns="SettlementPoint", values="Price"
    ).sort_index()
    return wide.droplevel("Occurrence")


def positive_log_returns(prices, *, within_day=False):
    """Task 4 returns, with each column's lag taken at its previous positive quote.

    Only the lag reference is carried forward across a filtered quote. The
    current price and its return stay missing at that hour. Reset annually,
    or on each delivery day for weekday-filtered KPIs to avoid week-long lags.
    """
    positive = prices.where(prices.gt(0))
    period = prices.index.normalize() if within_day else prices.index.year
    retained = positive.groupby(period, sort=False).ffill()
    previous = retained.groupby(period, sort=False).shift(1)
    return np.log(positive.div(previous))


def dollar_changes(prices):
    """Signed changes between adjacent one-hour clock labels in the same year.

    A missing spring hour or an ambiguous repeated label cannot establish a
    one-hour interval from these files. Exclude those pairs from dollar-change
    risk. A move through zero remains a fully observed dollar change.
    """
    changes = prices.groupby(prices.index.year, sort=False).diff()
    one_hour = prices.index.to_series().diff().eq(pd.Timedelta(hours=1))
    return changes.where(one_hour, axis="index")


def normalized_shapes(price):
    """Pool history by month, weekday and hour, giving each of the 24 slots equal weight.

    Unequal observation counts around DST must not give an hour extra weight
    in the denominator. A negative daily mean is valid (e.g. December Thursdays
    at HB_PAN). An incomplete profile or zero denominator has no defined shape.
    """
    dates = price.index
    means = price.groupby([dates.month, dates.dayofweek + 1, dates.hour]).mean()
    hourly = means.unstack().reindex(columns=HOURS)
    hourly.index.names = ["Month", "DayOfWeek"]
    denominator = hourly.mean(axis=1, skipna=False)
    return hourly.div(denominator.where(denominator.ne(0)), axis="index")


def use_task_values(computed, saved):
    """Prefer exported task values where raw observations support the metric."""
    return saved.reindex_like(computed).fillna(computed).where(computed.notna())


class MarketData:
    """The immutable historical inputs and small tables shared by the four views."""

    def __init__(self, raw_dir=RAW_DIR, output_dir=OUTPUT_DIR):
        self.output_dir = Path(output_dir)
        self.prices = read_prices(Path(raw_dir))
        self.points = sorted(p for p in self.prices if p.startswith(("HB_", "LZ_")))
        self.hubs = [p for p in self.points if p.startswith("HB_")]
        dates = self.prices.index
        self.years = tuple(range(dates.min().year, dates.max().year + 1))

        self.monthly = self.prices.resample("MS").mean()
        hubs = self.prices[self.hubs]
        annual = hubs.groupby(dates.year)
        self.log_vol = positive_log_returns(hubs).groupby(dates.year).std(ddof=1)
        # A zero count is meaningful only when there were prices to examine.
        self.negative_hours = hubs.lt(0).groupby(dates.year).sum().where(annual.count().gt(0))
        self.p95 = annual.quantile(0.95)
        self.p99 = annual.quantile(0.99)
        self.change_vol = dollar_changes(hubs).groupby(dates.year).std(ddof=1)

        monthly_path = self.output_dir / "AveragePriceByMonth.csv"
        volatility_path = self.output_dir / "HourlyVolatilityByYear.csv"
        if monthly_path.is_file():
            saved = pd.read_csv(monthly_path)
            saved["Date"] = pd.to_datetime(saved[["Year", "Month"]].assign(Day=1))
            self.monthly = use_task_values(
                self.monthly, saved.pivot(index="Date", columns="SettlementPoint", values="AveragePrice")
            )
        if volatility_path.is_file():
            saved = pd.read_csv(volatility_path).pivot(
                index="Year", columns="SettlementPoint", values="HourlyVolatility"
            )
            self.log_vol = use_task_values(self.log_vol, saved)

        self.profiles = {}
        profile_grid = pd.MultiIndex.from_product(
            [range(1, 13), range(1, 8)], names=["Month", "DayOfWeek"]
        )
        profile_files = 0
        for point in self.points:
            profile = normalized_shapes(self.prices[point]).reindex(profile_grid)
            path = self.output_dir / "hourlyShapeProfiles" / f"profile_{point}.csv"
            if path.is_file():
                saved = pd.read_csv(path).set_index(["Month", "DayOfWeek"])[PROFILE_COLUMNS]
                profile = use_task_values(profile, saved.set_axis(HOURS, axis="columns"))
                profile_files += 1
            self.profiles[point] = profile
        if not (monthly_path.is_file() and volatility_path.is_file() and profile_files == len(self.points)):
            print("Usage: python price_explorer.py works before main.py has been run. "
                  "Missing task CSVs are calculated from the raw history for this session.")
        print(f"Monthly {self.monthly.shape} | missing point-months: {self.monthly.isna().sum().sum()} | "
              f"available hub-years: {self.log_vol.count().sum()} | saved profiles: {profile_files}")

    def history(self, points, first, last):
        return self.prices.loc[str(first):str(last), list(points)]


def summarize(prices, *, basis=False, within_day=False):
    """Pool observed point-hours, computing returns within each point before pooling.

    Shape-view statistics describe the underlying signed prices on the selected
    weekdays. Basis-view statistics describe the matched hourly spread. Its
    volatility uses signed dollar changes because congestion spreads cross zero.
    """
    values = prices.to_numpy(dtype=float).ravel()
    values = values[~np.isnan(values)]
    if not values.size:
        return ("0", "—", "—", "—", "—", "—", "—")
    changes = dollar_changes(prices) if basis else positive_log_returns(prices, within_day=within_day)
    sample = changes.to_numpy(dtype=float).ravel()
    sample = sample[~np.isnan(sample)]
    sigma = format(sample.std(ddof=1), ",.2f" if basis else ".4f") if sample.size > 1 else "—"
    levels = (values.mean(), np.median(values), values.min(), values.max())
    return (f"{values.size:,}", *(f"{v:,.2f}" for v in levels), f"{(values < 0).sum():,}", sigma)


def matched_basis(prices, point_a, point_b):
    """Pair quotes for the same delivery hour before averaging the signed A − B spread.

    In April 2019 HB_PAN covers only the 6th onward. Subtracting two independent
    monthly means would mix different delivery hours in that first month.
    """
    return (prices[point_a] - prices[point_b]).to_frame(f"{point_a} − {point_b}")


def year_label(first, last):
    return str(first) if first == last else f"{first}–{last}"


def title(figure, text):
    figure.suptitle(text, fontsize=14, fontweight="semibold", color=INK)


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#9babb2")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.7)


def chart_message(ax, text):
    ax.text(0.5, 0.50, text, transform=ax.transAxes, ha="center", va="center",
            color=MUTED, fontsize=10, wrap=True)


def point_legend(figure, points, colors):
    if points:
        handles = [Line2D([], [], color=colors[p], lw=2, marker="o", markersize=4, label=p) for p in points]
        figure.legend(handles=handles, loc="outside lower center", ncols=min(5, len(points)),
                      frameon=False, fontsize=8, columnspacing=1.2)


def draw_monthly(figure, monthly, colors, first, last, *, basis=False):
    """Draw the full requested calendar, leaving unavailable months as line breaks."""
    ax = figure.subplots()
    kind = "Monthly mean basis spread" if basis else "Monthly average spot price"
    title(figure, f"{kind}  ·  {year_label(first, last)}")
    for point in monthly:
        ax.plot(monthly.index, monthly[point], color=colors.get(point, ACCENT),
                linewidth=1.9, marker="o", markersize=3)
    if basis:
        ax.set_title(monthly.columns[0] + "  ·  matched delivery hours", fontsize=10, color=MUTED)
        if monthly.notna().any().any():
            ax.axhline(0, color=MUTED, lw=0.8, ls="--")
    else:
        point_legend(figure, list(monthly.columns), colors)
    if not monthly.notna().any().any():
        chart_message(ax, "No observed prices in this period.")
    period = pd.date_range(f"{first}-01-01", f"{last}-12-01", freq="MS")
    step = max(1, int(np.ceil(len(period) / 10)))
    ax.set_xticks(period[::step])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.set_xlim(period[0] - pd.Timedelta(days=7), period[-1] + pd.Timedelta(days=7))
    ax.set(xlabel="Delivery month", ylabel=("Mean spread" if basis else "Mean price") + " ($/MWh)")
    style_axis(ax)


def draw_risk(figure, data, points, colors, first, last):
    """Compare both price tails with Task 4 and identify Task 6's all-hub annual leaders."""
    title(figure, f"Hub volatility and tail risk  ·  {year_label(first, last)}")
    axes = figure.subplots(2, 2, sharex=True).ravel()
    years = list(range(first, last + 1))
    panels = (
        (data.log_vol, "Positive-price log returns", "Unannualized σ (unitless)"),
        (data.negative_hours, "Hours below $0/MWh", "Observed hours"),
        (data.p99, "Upper tail  ·  P95 dashed / P99 solid", "Price ($/MWh)"),
        (data.change_vol, "Hourly dollar changes", "Unannualized σ ($/MWh)"),
    )
    winners = data.log_vol.max(axis=1).reindex(years)
    for ax, (table, heading, unit) in zip(axes, panels):
        visible = table.reindex(index=years, columns=points)
        for point in points:
            color = colors[point]
            ax.plot(years, visible[point], color=color, marker="o", lw=1.7, ms=4)
            if table is data.log_vol:
                won = visible[point].eq(winners)
                ax.scatter(winners.index[won], winners[won], marker="D", s=65, facecolors="none",
                           edgecolors=color, zorder=4)
            if table is data.p99:
                ax.plot(years, data.p95[point].reindex(years), color=color, ls="--", marker="x", lw=1.2, ms=4)
        ax.set(title=heading, ylabel=unit, xticks=years, xlim=(first - 0.25, last + 0.25))
        ax.title.set_fontsize(10)
        if visible.isna().all().all():
            chart_message(ax, "No observations")
        style_axis(ax)
    for ax in axes[2:]:
        ax.set_xlabel("Delivery year")
    point_legend(figure, points, colors)


def draw_shapes(figure, profiles, points, colors, month, weekday):
    """Overlay signed, normalized profiles and explain HB_PAN's missing first quarter."""
    ax = figure.subplots()
    title(figure, f"Normalized hourly prices  ·  {calendar.month_name[month]} / {WEEKDAYS[weekday - 1]}")
    drawn = []
    for point in points:
        curve = profiles[point].loc[(month, weekday)]
        if curve.notna().all():
            ax.plot(HOURS, curve, marker="o", ms=3.5, lw=1.8, color=colors[point])
            drawn.append(point)
    if "HB_PAN" in points and month <= 3:
        ax.set_title(f"HB_PAN has no January–March profile. {PAN_COVERAGE}", fontsize=10, color=MUTED)
    if drawn:
        ax.axhline(1, color=MUTED, ls="--", lw=0.9)
        point_legend(figure, drawn, colors)
    else:
        chart_message(ax, "No complete 24-hour profile for this selection.")
    ax.set(xlim=(0, 23), xticks=[0, 3, 6, 9, 12, 15, 18, 21, 23],
           xlabel="Hour beginning (local clock)", ylabel="Price / 24-hour mean (unitless)")
    style_axis(ax)


def draw_duration(figure, price, first, last, zoom):
    """Pair the empirical exceedance curve with mean prices by local month and hour.

    Each observed hour owns an equal horizontal step. Zoom changes the view
    limits only. The heatmap retains missing month-hour cells and uses its own
    full price scale so the months and hours of scarcity can be located.
    """
    title(figure, f"{price.name}  ·  {year_label(first, last)}")
    curve, heat = figure.subplots(1, 2)
    values = np.sort(price.dropna().to_numpy())[::-1]
    curve.set(title="Price duration curve", xlabel="Share of observed hours (%)", ylabel="Price ($/MWh)",
              xlim=(0, 100), xticks=range(0, 101, 20))
    heat.set(title="Mean price by month and hour", xlabel="Hour beginning (local clock)", ylabel="Delivery month",
             xlim=(-0.5, 23.5), ylim=(0.5, 12.5), xticks=[0, 4, 8, 12, 16, 20, 23])
    heat.set_yticks(range(1, 13), list(calendar.month_abbr)[1:])
    for ax in (curve, heat):
        ax.title.set_fontsize(11)
    style_axis(curve)
    if zoom:
        curve.set_ylim(-50, 250)
    if not values.size:
        for ax in (curve, heat):
            chart_message(ax, "No observed prices in this period.")
        return

    curve.step(np.linspace(0, 100, values.size + 1), np.append(values, values[-1]),
               where="post", color=ACCENT, lw=1.6)
    curve.axhline(0, color=MUTED, ls="--", lw=0.8)
    hourly = price.groupby([price.index.month, price.index.hour]).mean().unstack()
    matrix = hourly.reindex(index=range(1, 13), columns=HOURS).to_numpy()
    signed = np.nanmin(matrix) < 0 < np.nanmax(matrix)
    cmap = colormaps["RdBu_r" if signed else "viridis"].with_extremes(bad=MISSING)
    image = heat.imshow(np.ma.masked_invalid(matrix), aspect="auto", origin="lower", interpolation="nearest",
                        extent=(-0.5, 23.5, 0.5, 12.5), cmap=cmap, norm=TwoSlopeNorm(0) if signed else None)
    figure.colorbar(image, ax=heat, shrink=0.86, pad=0.025, label="Mean price ($/MWh)")
    heat.tick_params(labelsize=8)
    if np.isnan(matrix).any():
        heat.set_xlabel("Hour beginning (local clock)\nGray cells have no observations")


def dropdown(parent, label, choices, default, changed):
    ttk.Label(parent, text=label, style="Field.TLabel").pack(anchor="w")
    field = ttk.Combobox(parent, values=choices, state="readonly", width=10)
    field.current(choices.index(default) if default in choices else 0)
    field.pack(fill="x", pady=(3, 9))
    field.bind("<<ComboboxSelected>>", lambda event: changed())
    return field


class YearRange(ttk.Frame):
    """Inclusive year range. Moving one endpoint past the other moves both to that year."""

    def __init__(self, parent, years, changed, first=None):
        super().__init__(parent)
        self.changed = changed
        start, end = ttk.Frame(self), ttk.Frame(self)
        start.pack(side="left", fill="x", expand=True, padx=(0, 6))
        end.pack(side="left", fill="x", expand=True)
        self.first = dropdown(start, "From year", years, first or years[0], lambda: self.adjust("first"))
        self.last = dropdown(end, "Through year", years, years[-1], lambda: self.adjust("last"))
        self.pack(fill="x", pady=(2, 6))

    def get(self):
        return int(self.first.get()), int(self.last.get())

    def adjust(self, endpoint):
        first, last = self.get()
        if first > last:
            if endpoint == "first":
                self.last.set(first)
            else:
                self.first.set(last)
        self.changed()


class PointPicker(ttk.Frame):
    """One-click multi-selection that survives moving focus to another control."""

    def __init__(self, parent, points, defaults, changed, label="Settlement points"):
        super().__init__(parent)
        ttk.Label(self, text=label, style="Field.TLabel").pack(anchor="w")
        ttk.Label(self, text="Click a point to toggle it.", style="Hint.TLabel").pack(anchor="w", pady=(1, 4))
        box = ttk.Frame(self)
        box.pack(fill="x")
        self.listbox = tk.Listbox(
            box, height=min(8, len(points)), width=16, selectmode=tk.MULTIPLE, exportselection=False,
            activestyle="dotbox", relief="flat", highlightthickness=1, highlightbackground=GRID,
            highlightcolor=ACCENT, background="white", foreground=INK, selectbackground=ACCENT,
            selectforeground="white", font="TkDefaultFont",
        )
        scroll = ttk.Scrollbar(box, orient="vertical", command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scroll.set)
        self.listbox.pack(side="left", fill="x", expand=True)
        scroll.pack(side="right", fill="y")
        self.listbox.insert(tk.END, *points)
        for i, point in enumerate(points):
            if point in defaults:
                self.listbox.selection_set(i)
        if not self.listbox.curselection() and points:
            self.listbox.selection_set(0)
        self.listbox.bind("<<ListboxSelect>>", lambda event: changed())
        self.pack(fill="x")

    def get(self):
        return [self.listbox.get(i) for i in self.listbox.curselection()]


@dataclass
class Selection:
    """A chart's underlying hourly sample, export filename suffix and KPI context."""

    prices: pd.DataFrame
    filename: str
    scope: str
    basis: bool = False
    within_day: bool = False


class ExplorerTab(ttk.Frame):
    """One persistent canvas per tab. Redraws and PNG exports share the same Figure."""

    def __init__(self, parent, data, colors, changed):
        super().__init__(parent)
        self.data, self.colors, self.changed = data, colors, changed
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self.controls = ttk.Frame(self, padding=(12, 12))
        self.controls.grid(row=0, column=0, sticky="ns")
        self.figure = Figure(figsize=(8, 4.5), dpi=100, layout="constrained", facecolor="white")
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().grid(row=0, column=1, sticky="nsew")

    def note(self, text):
        ttk.Separator(self.controls).pack(fill="x", pady=(12, 7))
        ttk.Label(self.controls, text=text, wraplength=185, justify="left",
                  style="Hint.TLabel").pack(anchor="w")


class MonthlyTab(ExplorerTab):
    slug = "monthly"

    def __init__(self, parent, data, colors, changed):
        super().__init__(parent, data, colors, changed)
        self.years = YearRange(self.controls, data.years, changed)
        self.mode = tk.StringVar(self, value="prices")
        for label, value in (("Monthly prices", "prices"), ("Basis spread (A − B)", "basis")):
            ttk.Radiobutton(self.controls, text=label, value=value, variable=self.mode,
                            command=self.switch_mode).pack(anchor="w")
        selectors = ttk.Frame(self.controls)
        selectors.pack(fill="x", pady=(12, 0))
        selectors.columnconfigure(0, weight=1)
        self.level_controls = ttk.Frame(selectors)
        self.basis_controls = ttk.Frame(selectors)
        self.level_controls.grid(row=0, column=0, sticky="new")
        self.basis_controls.grid(row=0, column=0, sticky="new")
        self.picker = PointPicker(self.level_controls, data.points, ("HB_WEST", "HB_NORTH"), changed)
        self.point_a = dropdown(self.basis_controls, "Point A", data.points, "HB_WEST", changed)
        self.point_b = dropdown(self.basis_controls, "Point B", data.points, "HB_NORTH", changed)
        self.basis_controls.grid_remove()
        self.note("Monthly means include every observed price. Basis uses only hours with quotes at both points.")

    def switch_mode(self):
        if self.mode.get() == "basis":
            self.level_controls.grid_remove()
            self.basis_controls.grid()
        else:
            self.basis_controls.grid_remove()
            self.level_controls.grid()
        self.changed()

    def draw(self):
        first, last = self.years.get()
        basis = self.mode.get() == "basis"
        if basis:
            a, b = self.point_a.get(), self.point_b.get()
            source = self.data.history(dict.fromkeys((a, b)), first, last)
            levels = matched_basis(source, a, b)
            monthly = levels.resample("MS").mean()
            name, scope = f"{a}_minus_{b}", f"{a} − {b} · matched delivery hours"
            points = (a, b)
        else:
            points = self.picker.get()
            if not points:
                return None
            levels = self.data.history(points, first, last)
            monthly = self.data.monthly.loc[str(first):str(last), points]
            name, scope = "_".join(points), f"{len(points)} selected · observed point-hours"
        draw_monthly(self.figure, monthly, self.colors, first, last, basis=basis)
        coverage = f"  ·  {PAN_COVERAGE}" if "HB_PAN" in points else ""
        return Selection(levels, f"{name}_{first}-{last}", f"{year_label(first, last)} · {scope}{coverage}", basis=basis)


class RiskTab(ExplorerTab):
    slug = "risk"

    def __init__(self, parent, data, colors, changed):
        super().__init__(parent, data, colors, changed)
        self.years = YearRange(self.controls, data.years, changed)
        self.picker = PointPicker(self.controls, data.hubs, ("HB_NORTH", "HB_PAN", "HB_WEST"),
                                  changed, label="Settlement hubs")
        self.note("Open diamonds mark the highest log-return volatility among all hubs in each year. "
                  "Negative hours capture a wind-curtailment signal. Upper-tail prices show scarcity exposure.")

    def draw(self):
        points = self.picker.get()
        if not points:
            return None
        first, last = self.years.get()
        draw_risk(self.figure, self.data, points, self.colors, first, last)
        coverage = f"  ·  {PAN_COVERAGE}" if "HB_PAN" in points else ""
        return Selection(self.data.history(points, first, last), f"{'_'.join(points)}_{first}-{last}",
                         f"{year_label(first, last)} · {len(points)} selected hubs · observed point-hours{coverage}")


class ShapeTab(ExplorerTab):
    slug = "shape"

    def __init__(self, parent, data, colors, changed):
        super().__init__(parent, data, colors, changed)
        months = [f"{month:02d}  {calendar.month_name[month]}" for month in range(1, 13)]
        self.month = dropdown(self.controls, "Delivery month", months, months[0], changed)
        self.weekday = dropdown(self.controls, "Day of week", WEEKDAYS, WEEKDAYS[0], changed)
        self.picker = PointPicker(self.controls, data.points, ("HB_NORTH", "HB_WEST"), changed)
        self.note("Each curve averages to 1 across 24 hour slots. Hour 0 is the source file’s X1. "
                  "Hourly statistics below use the underlying prices for the selected days.")

    def draw(self):
        points = self.picker.get()
        if not points:
            return None
        month, weekday = self.month.current() + 1, self.weekday.current() + 1
        draw_shapes(self.figure, self.data.profiles, points, self.colors, month, weekday)
        dates = self.data.prices.index
        levels = self.data.prices.loc[(dates.month == month) & (dates.dayofweek == weekday - 1), points]
        day = WEEKDAYS[weekday - 1]
        return Selection(levels, f"{'_'.join(points)}_m{month:02d}_{day}",
                         f"{calendar.month_name[month]} · {day} · all years · observed point-hours · within-day returns",
                         within_day=True)


class DurationTab(ExplorerTab):
    slug = "duration"

    def __init__(self, parent, data, colors, changed):
        super().__init__(parent, data, colors, changed)
        self.point = dropdown(self.controls, "Settlement point", data.points, "HB_WEST", changed)
        self.years = YearRange(self.controls, data.years, changed, first=data.years[-1])
        self.zoom = tk.BooleanVar(self, value=False)
        ttk.Checkbutton(self.controls, text="Zoom to −$50 to $250/MWh", variable=self.zoom,
                        command=changed).pack(anchor="w", pady=(1, 4))
        self.note("Zoom the duration curve to inspect ordinary hours. The heatmap keeps its full price scale "
                  "so summer scarcity remains visible by month and hour.")

    def draw(self):
        first, last = self.years.get()
        point, zoom = self.point.get(), self.zoom.get()
        levels = self.data.history([point], first, last)
        draw_duration(self.figure, levels[point], first, last, zoom)
        coverage = f"  ·  {PAN_COVERAGE}" if point == "HB_PAN" else ""
        return Selection(levels, f"{point}_{first}-{last}_{'zoom' if zoom else 'full'}",
                         f"{point} · {year_label(first, last)} · observed delivery hours{coverage}")


class PriceExplorer:
    """Connect the active tab, live KPI strip and the chart currently eligible for export."""

    def __init__(self, root, data):
        self.root, self.data = root, data
        self.pending = None
        self.selection = None
        root.title("ERCOT price explorer")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{min(1240, sw - 40)}x{min(815, sh - 80)}")
        root.minsize(min(900, sw - 40), min(665, sh - 80))
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        self.style()

        header = ttk.Frame(root, padding=(14, 8))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="ERCOT price explorer", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        years = year_label(data.years[0], data.years[-1])
        ttk.Label(header, text=f"Day-ahead settlement prices  ·  Hour beginning  ·  {years}",
                  style="Hint.TLabel").grid(row=1, column=0, sticky="w")
        self.save_button = ttk.Button(header, text="Save Chart to output/", command=self.save_chart,
                                      style="Save.TButton")
        self.save_button.grid(row=0, column=1, rowspan=2, sticky="e")

        palette = (*colormaps["tab10"].colors, *colormaps["Dark2"].colors)
        colors = {p: palette[i % len(palette)] for i, p in enumerate(data.points)}
        self.book = ttk.Notebook(root)
        self.book.grid(row=1, column=0, sticky="nsew", padx=10)
        self.tabs = {}
        for tab_type, label in (
            (MonthlyTab, "Monthly prices & basis"), (RiskTab, "Hub volatility & tail risk"),
            (ShapeTab, "Hourly shape profiles"), (DurationTab, "Price duration & heatmap"),
        ):
            tab = tab_type(self.book, data, colors, self.request_draw)
            self.tabs[str(tab)] = tab
            self.book.add(tab, text=label)
        self.book.bind("<<NotebookTabChanged>>", self.request_draw)

        strip = ttk.Frame(root, padding=(12, 6, 12, 8))
        strip.grid(row=2, column=0, sticky="ew")
        self.scope = tk.StringVar(root)
        ttk.Label(strip, textvariable=self.scope, style="Hint.TLabel", anchor="w").grid(
            row=0, column=0, columnspan=7, sticky="ew", pady=(0, 5))
        self.metric_names, self.metric_values = [], []
        for i, name in enumerate(("Point-hours", "Mean ($/MWh)", "Median ($/MWh)", "Min ($/MWh)",
                                  "Max ($/MWh)", "Negative hours", "Log σ (unann.)")):
            strip.columnconfigure(i, weight=1, uniform="metric")
            card = ttk.Frame(strip, style="Card.TFrame", padding=(8, 4))
            card.grid(row=1, column=i, sticky="nsew", padx=(0, 2))
            caption, value = tk.StringVar(root, value=name), tk.StringVar(root, value="—")
            ttk.Label(card, textvariable=caption, style="CardLabel.TLabel").pack(anchor="w")
            ttk.Label(card, textvariable=value, style="CardValue.TLabel").pack(anchor="w")
            self.metric_names.append(caption)
            self.metric_values.append(value)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.request_draw()

    def style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        family = tkfont.nametofont("TkDefaultFont", root=self.root).actual("family")
        background = "#eef3f4"
        self.root.configure(background=background)
        style.configure(".", background=background, foreground=INK, font=(family, 9))
        style.configure("TNotebook.Tab", padding=(10, 6))
        style.map("TNotebook.Tab", background=[("selected", "white")], foreground=[("selected", ACCENT)])
        style.configure("TCombobox", fieldbackground="white")
        style.configure("Title.TLabel", font=(family, 17, "bold"))
        style.configure("Field.TLabel", font=(family, 9, "bold"))
        style.configure("Hint.TLabel", foreground=MUTED)
        style.configure("Save.TButton", padding=(12, 7), background=ACCENT, foreground="white")
        style.map("Save.TButton", background=[("disabled", MUTED), ("active", "#08565b")])
        style.configure("Card.TFrame", background="white")
        style.configure("CardLabel.TLabel", background="white", foreground=MUTED, font=(family, 9))
        style.configure("CardValue.TLabel", background="white", foreground=INK, font=(family, 14, "bold"))

    def request_draw(self, event=None):
        if self.pending is None:
            self.pending = self.root.after_idle(self.refresh)

    def refresh(self):
        self.pending = None
        tab = self.tabs[self.book.select()]
        tab.figure.clear()
        self.selection = selection = tab.draw()
        if selection is None:
            ax = tab.figure.subplots()
            ax.set_axis_off()
            chart_message(ax, "Select a settlement point to draw this chart.")
            self.scope.set("Hourly statistics · no settlement points selected")
            summary = ("0", "—", "—", "—", "—", "—", "—")
            self.save_button.state(["disabled"])
        else:
            self.scope.set(f"Hourly statistics  ·  {selection.scope}")
            summary = summarize(selection.prices, basis=selection.basis, within_day=selection.within_day)
            self.save_button.state(["!disabled"])
        basis = selection is not None and selection.basis
        self.metric_names[0].set("Paired hours" if basis else "Point-hours")
        self.metric_names[-1].set("Δ basis σ ($/MWh)" if basis else "Log σ (unann.)")
        for field, value in zip(self.metric_values, summary):
            field.set(value)
        tab.canvas.draw_idle()

    def save_chart(self):
        """Save the displayed figure at print resolution, including its current filters and zoom."""
        if self.pending is not None:
            self.root.after_cancel(self.pending)
            self.refresh()
        if self.selection is None:
            return
        tab = self.tabs[self.book.select()]
        filename = f"explorer_{tab.slug}_{self.selection.filename}.png"
        path = self.data.output_dir / filename
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tab.figure.savefig(path, dpi=300, bbox_inches="tight")
        except OSError as error:
            messagebox.showerror("Could not save chart", str(error), parent=self.root)
            return
        self.scope.set(f"Saved to output/{filename}")
        print(f"Saved {path}")

    def close(self):
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        for tab in self.tabs.values():
            tab.figure.clear()
        self.root.destroy()


def main():
    try:
        data = MarketData()
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
    root = tk.Tk()
    PriceExplorer(root, data)
    root.mainloop()


if __name__ == "__main__":
    main()
