# One Day or Three?

## Hong Kong and Kazakhstan Equities After U.S. Sell-Offs

An independent event-study project examining how the Hang Seng Index and Kazakhstan's KASE Index perform after sharp declines in the S&P 500.

The study compares cumulative returns over the first and third local trading days while accounting for differences in trading calendars.

## Main findings

- Main sample: 65 calendar-filtered events from 2017–2025
- Overlapping-window groups: 47
- Day 1 KASE–HSI gap: +0.669 percentage points
- Day 3 KASE–HSI gap: +0.459 percentage points
- Change from Day 1 to Day 3: −0.210 percentage points
- Day 1 gap relative to the quiet-day benchmark: +0.606 percentage points

The confidence interval for the change from Day 1 to Day 3 includes zero, so the analysis does not establish that the gap narrows.

## Interactive website

The Streamlit app includes:

- Event Explorer
- Calendar Audit
- Sell-off threshold sensitivity
- Leave-one-year-out robustness checks
- Quiet-day benchmark
- Research figures and downloadable results

## Methods

The analysis uses Python, pandas, Plotly, and Streamlit. Uncertainty is assessed with cluster bootstrap and circular block bootstrap procedures.

## Repository structure

- `crossmarket_signals/app.py` — interactive Streamlit application
- `data/` — raw and processed data
- `results/` — analysis outputs
- `figures/` — research figures
- `.py` files — data preparation and analysis scripts
- `requirements.txt` — Python dependencies
