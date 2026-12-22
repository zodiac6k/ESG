import json
import numpy as np
import yfinance as yf
import pandas as pd
import requests
from datetime import datetime, UTC, timedelta
import os
import matplotlib.pyplot as plt
import time

# Get News API Key from environment
NEWS_API_KEY = os.getenv("NEWS_API_KEY")

# ESG Portfolio (same as before)
portfolio_allocations = {
    "ROK": {"weight": 5.56, "quantity": 27.35, "initial_price": 203.14},
    "EMR": {"weight": 4.44, "quantity": 75.09, "initial_price": 59.19},
    "HON": {"weight": 4.44, "quantity": 29.71, "initial_price": 149.62},
    "MSFT": {"weight": 7.78, "quantity": 38.50, "initial_price": 202.00},
    "NVDA": {"weight": 7.78, "quantity": 576.56, "initial_price": 13.49},
    "PLTR": {"weight": 4.44, "quantity": 467.84, "initial_price": 9.50},
    "CRWD": {"weight": 4.44, "quantity": 32.37, "initial_price": 137.32},
    "CGNX": {"weight": 3.33, "quantity": 54.05, "initial_price": 61.67},
    "AMAT": {"weight": 4.44, "quantity": 77.92, "initial_price": 57.04},
    "SNOW": {"weight": 3.33, "quantity": 13.28, "initial_price": 251.00},
    "SSYS": {"weight": 3.33, "quantity": 267.31, "initial_price": 12.47},
    "DDD": {"weight": 2.22, "quantity": 452.59, "initial_price": 4.91},
    "ROBO": {"weight": 16.67, "quantity": 349.31, "initial_price": 47.71},
    "SOXX": {"weight": 11.11, "quantity": 113.92, "initial_price": 97.53},
    "ESGU": {"weight": 11.11, "quantity": 155.38, "initial_price": 71.51},
    "ICLN": {"weight": 5.56, "quantity": 320.03, "initial_price": 17.36},
}


def fetch_live_prices(tickers):
    """Fetch the latest available close for each ticker.

    Returns (prices, dates): prices[ticker] is the last adjusted close (None if
    unavailable) and dates[ticker] is the trading date of that close.
    """
    results, dates = {}, {}
    for ticker in tickers:
        try:
            data = yf.download(ticker, period="5d", auto_adjust=False, progress=False)
            closes = data["Adj Close"].dropna() if not data.empty else data
            if len(closes):
                results[ticker] = float(closes.iloc[-1].item())
                dates[ticker] = closes.index[-1].strftime('%Y-%m-%d')
                print(f"✓ {ticker}: {results[ticker]:.2f} ({dates[ticker]})")
            else:
                print(f"⚠ No recent data for {ticker}")
                results[ticker] = None
        except Exception as e:
            print(f"⚠ Failed to fetch {ticker}: {e}")
            results[ticker] = None
    return results, dates

def fetch_newsapi_articles(ticker):
    """Fetch ESG-related news via NewsAPI"""
    if not NEWS_API_KEY:
        return None
    url = "https://newsapi.org/v2/everything"
    query = f'{ticker} AND (ESG OR sustainability OR environmental OR governance OR "social responsibility")'
    params = {
        'q': query,
        'apiKey': NEWS_API_KEY,
        'language': 'en',
        'sortBy': 'publishedAt',
        'pageSize': 1,
        'from': (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
    }
    try:
        response = requests.get(url, params=params, timeout=10)
        data = response.json()
        if data.get("status") == "ok" and data.get("articles"):
            article = data["articles"][0]
            return f'<a href="{article["url"]}" target="_blank">{article["title"]}</a>'
        else:
            print(f"⚠ No news or invalid key for {ticker}")
            return None
    except Exception as e:
        print(f"⚠ Error fetching news for {ticker}: {e}")
        return None


RISK_FREE_RATE = 0.03  # annual, used for the Sharpe ratio

# Custom policy benchmark: 80% equity / 20% fixed income, rebalanced monthly
CUSTOM_BENCH_NAME = "80/20 Equity/FI"
CUSTOM_BENCH_WEIGHTS = {"SPY": 0.80, "AGG": 0.20}  # SPY = US equity, AGG = US aggregate bonds


def blended_returns(prices, weights):
    """Daily returns of a fixed-weight mix, rebalanced at each month start."""
    rets = prices[list(weights)].pct_change(fill_method=None).dropna()
    w = pd.Series(weights)
    pieces, start_val = [], 1.0
    for _, month in rets.groupby(rets.index.to_period("M")):
        vals = (1 + month).cumprod().mul(w, axis=1).sum(axis=1) * start_val
        pieces.append(vals)
        start_val = vals.iloc[-1]
    value = pd.concat(pieces)
    first = value.iloc[0] - 1  # return on the first day
    out = value.pct_change()
    out.iloc[0] = first
    return out


def relative_metrics(port_rets, bench_rets):
    """Beta, correlation, tracking error, information ratio and Jensen's alpha vs a benchmark."""
    both = pd.concat([port_rets, bench_rets], axis=1, sort=True).dropna()
    rp, rb = both.iloc[:, 0], both.iloc[:, 1]
    beta = rp.cov(rb) / rb.var()
    active = rp - rb
    te = active.std() * np.sqrt(252)
    rf_d = RISK_FREE_RATE / 252
    alpha = ((rp - rf_d) - beta * (rb - rf_d)).mean() * 252
    return {
        "Beta": f"{beta:.2f}",
        "Correlation": f"{rp.corr(rb):.2f}",
        "Tracking Error": f"{te:.2%}",
        "Information Ratio": f"{(active.mean() * 252) / te:.2f}",
        "Jensen's Alpha": f"{alpha:+.2%}",
    }


def calculate_metrics(daily_returns):
    """Total return, CAGR and max drawdown from a series of daily returns.

    The CAGR uses the actual length of the period (first to last date),
    not a fixed number of years.
    """
    cum_return = (1 + daily_returns).cumprod()
    total_return = float(cum_return.iloc[-1] - 1)
    # Period starts at the close before the first return
    years = (daily_returns.index[-1] - daily_returns.index[0]).days / 365.25 + 1 / 252
    cagr = float(cum_return.iloc[-1] ** (1 / years) - 1)
    max_drawdown = float((cum_return / np.maximum.accumulate(cum_return) - 1).min())
    return total_return, cagr, max_drawdown


def calculate_sharpe_ratio(returns, risk_free_rate=RISK_FREE_RATE):
    """Annualized Sharpe ratio using excess return over the risk-free rate"""
    excess_returns = returns - risk_free_rate / 252  # daily risk-free rate
    return float((excess_returns.mean() * 252) / (returns.std() * np.sqrt(252)))

# Create output directories
os.makedirs("docs/charts", exist_ok=True)

# Fetch live prices
tickers = list(portfolio_allocations.keys())
live_prices, price_dates = fetch_live_prices(tickers)

# After fetching prices
missing_prices = [t for t, p in live_prices.items() if p is None]
for ticker in missing_prices:
    print(f"⚠️ Warning: Unable to get valid price for {ticker}")

# Add this function:
def get_company_names(tickers):
    """Get actual company names for tickers"""
    names = {}
    for ticker in tickers:
        try:
            info = yf.Ticker(ticker).info
            names[ticker] = info.get('longName', f"{ticker}")
        except:
            names[ticker] = f"{ticker}"
    return names

company_names = get_company_names(tickers)

# Build holdings list with news
holdings = []
for ticker, info in portfolio_allocations.items():
    price = live_prices.get(ticker)
    last_price = round(price, 2) if price is not None else None
    news_html = fetch_newsapi_articles(ticker) or "No news available"
    holdings.append({
        "ticker": ticker,
        "name": company_names.get(ticker, f"{ticker}"),
        "weight": f"{info['weight']}%",
        "quantity": info["quantity"],
        "initial_price": info["initial_price"],
        "last_price": last_price,
        "price_date": price_dates.get(ticker),
        "news": news_html
    })

# Backtest: Portfolio vs Benchmarks
benchmarks = ["QQQ", "SPY", "AGG"]
data = yf.download(tickers + benchmarks, start="2022-01-01", auto_adjust=False, progress=False)["Adj Close"]

# Portfolio Growth
weights = np.array([v["weight"] for v in portfolio_allocations.values()])
weights = weights / weights.sum()
portfolio_returns = data[tickers].pct_change(fill_method=None).dropna().dot(weights)
portfolio_growth = (1 + portfolio_returns).cumprod()

# Benchmark Growth
qqq_growth = (1 + data["QQQ"].pct_change(fill_method=None).dropna()).cumprod()
spy_growth = (1 + data["SPY"].pct_change(fill_method=None).dropna()).cumprod()
custom_returns = blended_returns(data, CUSTOM_BENCH_WEIGHTS)
custom_growth = (1 + custom_returns).cumprod()

# Plot comparison chart
plt.figure(figsize=(10, 5))
plt.plot(portfolio_growth.index, portfolio_growth, label="ESG Portfolio", linewidth=2)
plt.plot(qqq_growth.index, qqq_growth, label="QQQ Benchmark", linestyle="--")
plt.plot(spy_growth.index, spy_growth, label="SPY Benchmark", linestyle="--")
plt.plot(custom_growth.index, custom_growth, label=f"{CUSTOM_BENCH_NAME} (SPY/AGG)", linestyle="--", color="black")
plt.title("Portfolio vs Benchmarks Growth")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("docs/charts/portfolio_growth_since_2022.png")
plt.close()

# Calculate metrics
portfolio_total_return, portfolio_cagr, portfolio_mdd = calculate_metrics(portfolio_returns)
qqq_total_return, qqq_cagr, qqq_mdd = calculate_metrics(data["QQQ"].pct_change(fill_method=None).dropna())
spy_total_return, spy_cagr, spy_mdd = calculate_metrics(data["SPY"].pct_change(fill_method=None).dropna())
portfolio_sharpe = calculate_sharpe_ratio(portfolio_returns)
qqq_sharpe = calculate_sharpe_ratio(data["QQQ"].pct_change(fill_method=None).dropna())
spy_sharpe = calculate_sharpe_ratio(data["SPY"].pct_change(fill_method=None).dropna())
custom_total_return, custom_cagr, custom_mdd = calculate_metrics(custom_returns)
custom_sharpe = calculate_sharpe_ratio(custom_returns)

benchmark_metrics = {
    "Portfolio": {
        "Total Return": f"{portfolio_total_return:.2%}",
        "CAGR": f"{portfolio_cagr:.2%}",
        "Max Drawdown": f"{portfolio_mdd:.2%}",
        "Sharpe Ratio": f"{portfolio_sharpe:.2f}"
    },
    "QQQ": {
        "Total Return": f"{qqq_total_return:.2%}",
        "CAGR": f"{qqq_cagr:.2%}",
        "Max Drawdown": f"{qqq_mdd:.2%}",
        "Sharpe Ratio": f"{qqq_sharpe:.2f}"
    },
    "SPY": {
        "Total Return": f"{spy_total_return:.2%}",
        "CAGR": f"{spy_cagr:.2%}",
        "Max Drawdown": f"{spy_mdd:.2%}",
        "Sharpe Ratio": f"{spy_sharpe:.2f}"
    },
    CUSTOM_BENCH_NAME: {
        "Total Return": f"{custom_total_return:.2%}",
        "CAGR": f"{custom_cagr:.2%}",
        "Max Drawdown": f"{custom_mdd:.2%}",
        "Sharpe Ratio": f"{custom_sharpe:.2f}"
    }
}

# Portfolio relative to each benchmark
relative = {CUSTOM_BENCH_NAME: relative_metrics(portfolio_returns, custom_returns),
            "SPY": relative_metrics(portfolio_returns, data["SPY"].pct_change(fill_method=None)),
            "QQQ": relative_metrics(portfolio_returns, data["QQQ"].pct_change(fill_method=None))}
relative[CUSTOM_BENCH_NAME]["Excess CAGR"] = f"{portfolio_cagr - custom_cagr:+.2%}"
relative["SPY"]["Excess CAGR"] = f"{portfolio_cagr - spy_cagr:+.2%}"
relative["QQQ"]["Excess CAGR"] = f"{portfolio_cagr - qqq_cagr:+.2%}"

# === Final JSON Output ===
data_date = portfolio_returns.index[-1].strftime('%Y-%m-%d')  # last trading day in the data
output = {
    "portfolio_weights": {k: v["weight"] for k, v in portfolio_allocations.items()},
    "metrics": benchmark_metrics,
    "relative_to_benchmarks": relative,
    "custom_benchmark": {"name": CUSTOM_BENCH_NAME, "weights": CUSTOM_BENCH_WEIGHTS, "rebalance": "monthly"},
    "metrics_period": {"start": portfolio_returns.index[0].strftime('%Y-%m-%d'), "end": data_date,
                       "risk_free_rate": RISK_FREE_RATE},
    "holdings": holdings,
    "missing_prices": missing_prices,
    "last_updated": datetime.now(UTC).replace(microsecond=0).isoformat(),
    "data_date": data_date,
    "chart_path": "charts/portfolio_growth_since_2022.png"
}

with open("docs/portfolio.json", "w") as f:
    json.dump(output, f, indent=2)

print(f"Portfolio updated with market data up to {data_date}.")
if missing_prices:
    print(f"⚠️ Missing prices (shown as null): {', '.join(missing_prices)}")

# Set NEWS_API_KEY environment variable before running:
# Windows: set NEWS_API_KEY=your_api_key
# Linux/Mac: export NEWS_API_KEY=your_api_key
