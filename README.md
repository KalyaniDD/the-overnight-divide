# The Overnight Divide: a market-neutral overnight/intraday equity strategy

**FIN 7053 Algorithmic Trading: final project (Fall 2026)** · Repository: https://github.com/KalyaniDD/the-overnight-divide

The Overnight Divide holds each S&P 100 stock only during the half of the trading day (overnight or daytime) in which it has tended to rise, shorts the stocks that tend to fall, and stays dollar- and beta-neutral. Positions are sized by a cost-aware convex optimiser, tested walk-forward on 2019–2026, and paper-traded on Alpaca.

## Key results (out-of-sample, Jan 2019 – Nov 2026, after costs)

| Metric | The Overnight Divide | S&P 500 (SPY) |
|---|---|---|
| Sharpe ratio | 0.93 | 0.88 |
| Annual return | 17.1% | 16.8% |
| Volatility | 18.3% | 19.0% |
| Maximum drawdown | 16.9% | 33.8% |
| Beta to S&P 500 | −0.08 | 1.00 |
| COVID crash / 2022 bear / 2025 tariff shock | +29.7% / +14.7% / +1.9% | −33.5% / −24.1% / −18.6% |

Costs: 0.5 bp per side plus 0.30% p.a. borrow fees on overnight shorts. Sharpe ratios use returns as measured (the long-short returns are already excess returns; the risk-free rate is not subtracted).

**Limits, stated upfront:** the strategy trades about 7× its capital per day, so it is very cost-sensitive (break-even ≈ 1.5 bp per side), and square-root market impact limits capacity to roughly **$250k–$1M**.

## Live paper trading on Alpaca (Nov 30 – Dec 7, 2026)

The strategy was run on an Alpaca **paper** account ($100,000) with `notebooks/03_live_trader.ipynb`: 10 trading runs over 6 trading days, **224 filled orders**, each book dollar-neutral (e.g. Nov 30: long $97,984 / short $99,838).

- **Execution:** the design uses opening/closing auction orders (OPG/CLS). Alpaca's paper account let most auction orders expire, so the live test used regular market orders shortly after the open and before the close.
- **Implementation shortfall** (fill price vs. price when the order was sent): **3.0 bp** value-weighted average (median 3.2 bp) across the 224 fills. This is well above the 0.5 bp assumed for auction execution and above the ≈1.5 bp break-even, which is why auction execution matters for this strategy.
- **Flips:** Alpaca rejects one order that turns a long into a short (or back), so such positions are closed first and reopened on the next run. The automated workflow therefore runs the trader twice per session.

## The idea

Every stock's daily return splits into an **overnight** part (previous close → open) and an **intraday** part (open → close). Individual investors tend to trade at the open and institutions during the day, so each half shows its own persistent pattern, and the two halves pull against each other: a *tug of war* ([Lou, Polk & Skouras, *Journal of Financial Economics*, 2019](https://researchonline.lse.ac.uk/id/eprint/87481)). In our data, stocks with the best past overnight returns beat the worst by +8.5 bp the next night but lose 5.2 bp the next day.

## How it works

1. **Signals:** mean overnight and intraday returns over 20/60/120/250 days, plus "combo" versions that reward the cross-period reversal. All 8 are z-scored across stocks and averaged (an ensemble, so no parameter is cherry-picked).
2. **Signal strength:** the slope of next-period returns on the z-score, re-estimated every 6 months on the previous 2 years (rolling walk-forward). A leg switches off if its slope turns negative.
3. **Portfolio construction** (one linear programme per switch, solved with CVXPY or SciPy HiGHS):
   maximise αᵀw − c·‖w − w_prev‖₁ subject to Σw = 0, βᵀw = 0, |wᵢ| ≤ 10%, ‖w‖₁ ≤ 2.
4. **Trading:** day leg from the open to the close, night leg from the close to the next open. Designed for auction orders (OPG/CLS); the paper test uses market orders because Alpaca's paper account let auction orders expire.
5. **Validation:** walk-forward testing, a placebo test (0 of 200 random portfolios beat the signal), Bonferroni / Benjamini-Hochberg / Benjamini-Yekutieli corrections, look-ahead and survivorship tests, cost sensitivity and a square-root impact capacity model.

## Repository structure

```
the-overnight-divide/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_download_data.ipynb   # download daily bars from Alpaca -> night_day_daily.csv
│   ├── 02_backtest.ipynb        # full backtest, robustness tests and charts (Colab)
│   └── 03_live_trader.ipynb     # paper trading on Alpaca, positions, live charts, IS
├── src/
│   ├── nightday.py              # strategy engine: signals, walk-forward, optimiser, backtest, metrics, capacity
│   ├── run_research.py          # runs every test in the deck -> results/
│   └── live_trader.py           # same logic as notebook 03, as a script (keys from env vars)
├── .github/workflows/
│   └── paper_trading.yml        # schedule for automated paper trading
├── results/                     # metrics.json, CSV tables and PNG charts from run_research.py
├── presentation/
│   └── The_Overnight_Divide_Deck.pptx
└── data/                        # (not committed) put night_day_daily.csv here
```

## How to run

**Google Colab (easiest)**
1. Open `notebooks/01_download_data.ipynb`, paste your Alpaca **paper** API keys, then Run all. It downloads `night_day_daily.csv`.
2. Open `notebooks/02_backtest.ipynb`, Run all, and upload the CSV when asked (about 10–15 minutes). It reproduces every number and chart in `results/`.
3. `notebooks/03_live_trader.ipynb` places paper trades: run the TRADE cell at 9:30–11:00 and 15:00–15:55 New York time. Paste your paper keys first, and set `SUBMIT_ORDERS = False` for a dry run.

**Locally**
```bash
pip install -r requirements.txt
# put night_day_daily.csv (from notebook 01) in data/
python src/run_research.py            # writes results/
python src/live_trader.py             # paste keys at the top first; dry run by default
```

## Automated paper trading (GitHub Actions)

`.github/workflows/paper_trading.yml` runs `src/live_trader.py` on weekdays at 9:40 am and 3:20 pm New York time (twice per session, 90 seconds apart, to complete long/short flips) (winter schedule; shift both times one hour earlier in UTC when daylight saving starts).

1. In the repository: **Settings → Secrets and variables → Actions → New repository secret**. Add `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` (paper keys).
2. On the **Variables** tab add `SUBMIT_ORDERS` = `true`. Leave it unset to run in dry-run mode, which prints orders only.
3. **Actions** tab → *The Overnight Divide paper trading* → **Run workflow** to test it once by hand.

Each run's output is under the Actions tab, and order logs are saved as run artifacts. On market holidays the script detects the closed market and only previews. Half-day closes (1 pm) are not yet handled.

## Known limitations

- The universe is today's S&P 100 list, so there is some survivorship bias (tested by removing late listings and the 7 biggest winners: Sharpe 0.99 / 1.03).
- Daily bar open/close prices stand in for official auction prices; there is no earnings-date filter.
- Live paper fills cost about 3 bp per trade with market orders (see above), so the backtest's 0.5 bp assumption requires auction execution.
- Not sector-neutral: the book can tilt (e.g. long banks, short software); only overall market beta is neutralised.
- The day leg alone is not statistically significant; it earns its place through diversification (correlation with the night leg ≈ 0).
- Results depend on the training window: rolling 2 years 0.93, anchored 1.11, rolling 1 year 0.18 (too noisy). The 2-year window was fixed in advance.
- Capacity estimates rest on an impact model (Y = 0.5 and 1) and have not been tested with real money.

## Data and keys

Market data comes from the Alpaca Market Data API and is **not** included in this repository; regenerate it with notebook 01. **Never commit API keys**: the code contains only placeholders.

*Educational project; not investment advice.*
