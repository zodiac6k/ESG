import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import shutil

# -----------------------------
# CONFIGURATION
# -----------------------------
START_DATE = "2019-01-01"
# End date = tomorrow, so the latest close is always included
# (yfinance treats "end" as exclusive). Was hard-coded to 2025-07-01,
# which froze the dashboard at July 2025.
END_DATE = (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
INITIAL_INVESTMENT = 100000  # USD
RISK_FREE_RATE = 0.03  # annual, used for the Sharpe ratio

# Custom policy benchmark: 80% equity / 20% fixed income, rebalanced monthly
CUSTOM_BENCH_NAME = "80/20 Equity/FI"
CUSTOM_BENCH_WEIGHTS = {"SPY": 0.80, "AGG": 0.20}  # SPY = US equity, AGG = US aggregate bonds
ROLLING_WINDOW = 126  # ~6 months

# Portfolio tickers and weights
stocks = [
    "ROK", "EMR", "HON", "MSFT", "NVDA", "PLTR", "CRWD",
    "CGNX", "AMAT", "SNOW", "SSYS", "DDD"
]
etfs = ["ROBO", "SOXX", "ESGU", "ICLN"]
portfolio = stocks + etfs

weights = {
    "ROK": 0.05, "EMR": 0.04, "HON": 0.04, "MSFT": 0.07, "NVDA": 0.07,
    "PLTR": 0.04, "CRWD": 0.04, "CGNX": 0.03, "AMAT": 0.04, "SNOW": 0.03,
    "SSYS": 0.03, "DDD": 0.02, "ROBO": 0.15, "SOXX": 0.10,
    "ESGU": 0.10, "ICLN": 0.05
}
weights = {k: v / sum(weights.values()) for k, v in weights.items()}

# -----------------------------
# DOWNLOAD PORTFOLIO DATA
# -----------------------------
pft_raw = yf.download(portfolio, start=START_DATE, end=END_DATE, auto_adjust=False)

# Handle MultiIndex or single-level columns
if isinstance(pft_raw.columns, pd.MultiIndex):
    if "Adj Close" in pft_raw.columns.levels[0]:
        data = pft_raw["Adj Close"].dropna()
    else:
        data = pft_raw["Close"].dropna()
else:
    data = pft_raw.dropna()

# Drop missing tickers & adjust weights
data = data.dropna(axis=1)
weights = {k: v for k, v in weights.items() if k in data.columns}
if not weights:
    raise ValueError("No valid tickers with available data!")

# -----------------------------
# CALCULATE QUANTITIES & VALUE
# -----------------------------
first_prices = data.iloc[0]
quantities = {t: (weights[t] * INITIAL_INVESTMENT) / first_prices[t] for t in weights}

# Portfolio value
portfolio_values = data[list(weights.keys())].mul(list(quantities.values()), axis=1).sum(axis=1)
portfolio_returns = portfolio_values.pct_change().dropna()

# -----------------------------
# BENCHMARK DATA
# -----------------------------
bench_raw = yf.download(["QQQ", "SPY", "ESGU", "AGG"], start=START_DATE, end=END_DATE, auto_adjust=False)

# Handle MultiIndex or single-level columns
if isinstance(bench_raw.columns, pd.MultiIndex):
    if "Adj Close" in bench_raw.columns.levels[0]:
        bench_data = bench_raw["Adj Close"].dropna()
    else:
        bench_data = bench_raw["Close"].dropna()
else:
    bench_data = bench_raw.dropna()

def blended_benchmark(prices, weights):
    """Value series (starts at 1.0) of a fixed-weight mix, rebalanced at each month start."""
    rets = prices[list(weights)].pct_change().fillna(0)
    w = pd.Series(weights)
    pieces, start_val = [], 1.0
    for _, month in rets.groupby(rets.index.to_period("M")):
        vals = (1 + month).cumprod().mul(w, axis=1).sum(axis=1) * start_val
        pieces.append(vals)
        start_val = vals.iloc[-1]
    return pd.concat(pieces)


# Start the custom benchmark on the portfolio's first date, at the same price scale as SPY
bench_data = bench_data.loc[bench_data.index >= portfolio_values.index[0]].copy()
bench_data[CUSTOM_BENCH_NAME] = blended_benchmark(bench_data, CUSTOM_BENCH_WEIGHTS) * bench_data["SPY"].iloc[0]
BENCHMARKS = ["QQQ", "SPY", "ESGU", CUSTOM_BENCH_NAME]

# -----------------------------
# PERFORMANCE SNAPSHOT
# -----------------------------
last_val = portfolio_values.iloc[-1]
prev_val = portfolio_values.iloc[-2]
daily_change_pct = ((last_val - prev_val) / prev_val) * 100
arrow = "↑" if daily_change_pct > 0 else "↓"
color_daily = "#28a745" if daily_change_pct > 0 else "#dc3545"

bench_daily = {}
for b in BENCHMARKS:
    bench_daily[b] = ((bench_data[b].iloc[-1] - bench_data[b].iloc[-2]) / bench_data[b].iloc[-2]) * 100

# -----------------------------
# PORTFOLIO METRICS
# -----------------------------
def series_metrics(values):
    """CAGR (actual calendar years), volatility, Sharpe (excess over risk-free) and max drawdown."""
    values = values.dropna()
    rets = values.pct_change().dropna()
    years = (values.index[-1] - values.index[0]).days / 365.25
    cagr = (values.iloc[-1] / values.iloc[0]) ** (1 / years) - 1
    vol = rets.std() * np.sqrt(252)
    sharpe = ((rets - RISK_FREE_RATE / 252).mean() * 252) / vol
    mdd = ((values / values.cummax()) - 1).min()
    return cagr, vol, sharpe, mdd


def fmt_metrics(m):
    cagr, vol, sharpe, mdd = m
    return [f"{cagr*100:.2f}%", f"{vol*100:.2f}%", f"{sharpe:.2f}", f"{mdd*100:.2f}%"]


cagr, volatility, sharpe, max_drawdown = series_metrics(portfolio_values)

metrics = pd.DataFrame({
    "Portfolio": fmt_metrics((cagr, volatility, sharpe, max_drawdown)),
    "QQQ": fmt_metrics(series_metrics(bench_data["QQQ"])),
    "SPY": fmt_metrics(series_metrics(bench_data["SPY"])),
    "ESGU": fmt_metrics(series_metrics(bench_data["ESGU"])),
    CUSTOM_BENCH_NAME: fmt_metrics(series_metrics(bench_data[CUSTOM_BENCH_NAME])),
}, index=["CAGR", "Volatility", f"Sharpe Ratio (rf {RISK_FREE_RATE:.0%})", "Max Drawdown"])


def relative_metrics(port_values, bench_values):
    """Portfolio vs benchmark: excess CAGR, beta, tracking error, information ratio, Jensen's alpha."""
    both = pd.concat([port_values, bench_values], axis=1, sort=True).dropna()
    rp, rb = both.iloc[:, 0].pct_change().dropna(), both.iloc[:, 1].pct_change().dropna()
    beta = rp.cov(rb) / rb.var()
    active = rp - rb
    te = active.std() * np.sqrt(252)
    info_ratio = (active.mean() * 252) / te
    rf_d = RISK_FREE_RATE / 252
    alpha = ((rp - rf_d) - beta * (rb - rf_d)).mean() * 252
    excess_cagr = series_metrics(both.iloc[:, 0])[0] - series_metrics(both.iloc[:, 1])[0]
    corr = rp.corr(rb)
    return [f"{excess_cagr*100:+.2f}%", f"{beta:.2f}", f"{corr:.2f}", f"{te*100:.2f}%", f"{info_ratio:.2f}", f"{alpha*100:+.2f}%"]


relative = pd.DataFrame(
    {b: relative_metrics(portfolio_values, bench_data[b]) for b in [CUSTOM_BENCH_NAME, "SPY", "QQQ"]},
    index=["Excess CAGR", "Beta", "Correlation", "Tracking Error", "Information Ratio", "Jensen's Alpha (ann.)"])

# -----------------------------
# MULTI-TIMEFRAME COMPARISON
# -----------------------------
def calc_return(series, start_date):
    """% return from the last close on or before start_date to the latest close."""
    series = series.dropna()
    base = series.loc[series.index <= start_date]
    if base.empty:
        return np.nan
    return ((series.iloc[-1] / base.iloc[-1]) - 1) * 100


last_date = portfolio_values.index[-1]
timeframes = {
    "1M": last_date - pd.DateOffset(months=1),
    "3M": last_date - pd.DateOffset(months=3),
    "6M": last_date - pd.DateOffset(months=6),
    "YTD": pd.Timestamp(year=last_date.year, month=1, day=1) - pd.Timedelta(days=1),  # last close of prior year
    "1Y": last_date - pd.DateOffset(years=1),
    "Since Inception": portfolio_values.index[0],
}

comparison = pd.DataFrame(index=timeframes.keys())
comparison["Portfolio"] = [calc_return(portfolio_values, d) for d in timeframes.values()]
for b in BENCHMARKS:
    comparison[b] = [calc_return(bench_data[b], d) for d in timeframes.values()]

# FIX: use map() instead of applymap (removes deprecation warning)
comparison = comparison.map(lambda x: f"{x:.2f}%" if pd.notnull(x) else "-")

# -----------------------------
# PRICE CHANGE & NEWS
# -----------------------------
last_day_prices = data.iloc[-1]
prev_day_prices = data.iloc[-2]
price_change_colors = {
    t: "#28a745" if last_day_prices[t] - prev_day_prices[t] > 0 else "#dc3545"
    for t in weights
}

company_names = {}
news_data = {}
for t in weights.keys():
    try:
        company_names[t] = yf.Ticker(t).info.get("longName", t)
    except Exception:
        company_names[t] = t
    try:
        item = yf.Ticker(t).news[0]
        item = item.get("content", item)  # newer yfinance nests fields under "content"
        link = item.get("link") or (item.get("canonicalUrl") or {}).get("url")
        news_data[t] = f'<a href="{link}" target="_blank">{item["title"]}</a>' if link else "No news available"
    except Exception:
        news_data[t] = "No news available"

# -----------------------------
# CHARTS
# -----------------------------
os.makedirs("outputs/charts", exist_ok=True)

# Horizontal dashboard charts
fig, axs = plt.subplots(1, 3, figsize=(20, 6))

axs[0].plot(portfolio_values)
axs[0].set_title("Portfolio Value ($)")
axs[0].grid(True)

rolling_sharpe = (
    (portfolio_returns.rolling(ROLLING_WINDOW).mean() * 252) /
    (portfolio_returns.rolling(ROLLING_WINDOW).std() * np.sqrt(252))
)
axs[1].plot(rolling_sharpe)
axs[1].set_title("Rolling Sharpe Ratio")
axs[1].grid(True)

drawdown = (portfolio_values / portfolio_values.cummax()) - 1
axs[2].plot(drawdown, color="red")
axs[2].set_title("Drawdown")
axs[2].grid(True)

plt.tight_layout()
plt.savefig("outputs/charts/dashboard_charts.png")
plt.close()

# Portfolio vs Benchmarks growth
plt.figure(figsize=(10, 6))
base_val = portfolio_values.iloc[0]
plt.plot(portfolio_values / base_val * 100000, label="Portfolio", linewidth=2)
for b in BENCHMARKS:
    style = {"linestyle": "--", "color": "black"} if b == CUSTOM_BENCH_NAME else {}
    plt.plot(bench_data[b] / bench_data[b].iloc[0] * 100000, label=b, **style)
plt.title("Portfolio vs Benchmarks ($ Growth)")
plt.ylabel("Value ($)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("outputs/charts/portfolio_vs_benchmarks.png")
plt.close()

# -----------------------------
# GENERATE HTML DASHBOARD
# -----------------------------
os.makedirs("docs/charts", exist_ok=True)
shutil.copy("outputs/charts/dashboard_charts.png", "docs/charts/")
shutil.copy("outputs/charts/portfolio_vs_benchmarks.png", "docs/charts/")

# Portfolio table rows
table_rows = ""
for t in weights.keys():
    color = price_change_colors[t]
    table_rows += f"""
    <tr>
        <td>{t}</td>
        <td>{company_names[t]}</td>
        <td>{weights[t]*100:.2f}%</td>
        <td>{quantities[t]:.2f}</td>
        <td>{first_prices[t]:.2f}</td>
        <td style="color:{color}; font-weight:bold;">{last_day_prices[t]:.2f}</td>
        <td>{news_data[t]}</td>
    </tr>
    """

# Performance snapshot card
perf_html = f"""
<div style="padding:10px;background:#f1f3f5;border-radius:10px;margin-bottom:20px;">
<h2>Current Portfolio Value: ${last_val:,.2f} <span style="color:{color_daily};">{arrow} {daily_change_pct:.2f}%</span></h2>
<p>Market data as of {last_date:%d %b %Y} (latest close). Period since {portfolio_values.index[0]:%d %b %Y}.</p>
<p>{' | '.join(f"{b} daily: {bench_daily[b]:.2f}%" for b in BENCHMARKS)}</p>
</div>
"""

# Final HTML (UTF-8 safe)
html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>ESG Automation Portfolio</title>
    <style>
        body {{ font-family: Arial, sans-serif; padding: 20px; background-color: #f8f9fa; }}
        h1 {{ color: #2c3e50; }}
        table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: center; }}
        th {{ background-color: #2c3e50; color: white; }}
        tr:nth-child(even) {{ background-color: #f2f2f2; }}
        tr:hover {{ background-color: #ddd; }}
        img {{ max-width: 100%; display: block; margin: auto; }}
    </style>
</head>
<body>
    <h1>ESG Automation Portfolio Dashboard</h1>

    {perf_html}

    <h2>Portfolio Allocation & News</h2>
    <table>
        <tr>
            <th>Ticker</th><th>Name</th><th>Weight</th><th>Quantity</th>
            <th>Initial Price</th><th>Last Price</th><th>News</th>
        </tr>
        {table_rows}
    </table>

    <h2>Portfolio vs Benchmarks (Metrics)</h2>
    {metrics.to_html(classes="data", header=True)}

    <h2>Portfolio vs Benchmarks (Relative)</h2>
    <p>Custom benchmark: {CUSTOM_BENCH_NAME} = {' + '.join(f"{w:.0%} {t}" for t, w in CUSTOM_BENCH_WEIGHTS.items())}, rebalanced monthly.</p>
    {relative.to_html(classes="data", header=True)}

    <h2>Multi-Timeframe Performance (%)</h2>
    {comparison.to_html(classes="data", header=True)}

    <h2>Charts</h2>
    <img src="charts/dashboard_charts.png" alt="Dashboard Charts">
    <h3>Portfolio vs Benchmarks ($ Growth)</h3>
    <img src="charts/portfolio_vs_benchmarks.png" alt="Portfolio vs Benchmarks">
</body>
</html>
"""

# FIX: Use UTF-8 encoding for file write (avoids UnicodeEncodeError)
with open("docs/index.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("GitHub Pages dashboard generated at docs/index.html")
