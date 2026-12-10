# Project Rules & Analytical Standards

## Code Structure & Conciseness
- Write concise, vectorized Python (`pandas`, `numpy`). Never loop over DataFrame rows.
- Keep `main.py` strictly as a top-to-bottom orchestrator: define all paths, filenames, and parameters in `CONFIG` at the top, call functions from `src/`, and save outputs.
- Omit verbose docstrings, obvious syntax comments, and defensive boilerplate. Only comment non-obvious domain logic.
- Print compact verification checks after key steps (`shape`, date min/max, null count).

## Power Market & Econometric Guardrails
- Parse timestamps explicitly; inspect for Daylight Saving Time (23-hr spring / 25-hr fall days) and duplicate timestamps before resampling or lagging.
- Power prices can be zero or negative. NEVER apply `np.log(price)` directly for returns or volatility; use price differences ($\Delta P_t = P_t - P_{t-1}$) or floored returns, and label the exact metric in output columns.
- Prevent look-ahead bias: use `.shift(1)` or backward-looking windows for lagged features and rolling volatility.
- Always state annualization conventions ($\sqrt{8760}$ for hourly, $\sqrt{252}$ for daily).

## Visualizations
- Export high-DPI PNGs (`dpi=300`, `bbox_inches='tight'`) to `output/`.
- Include units (`$/MWh`), descriptive titles, and clear axis labels on every figure.