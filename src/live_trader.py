"""
The Overnight Divide: live (paper) trader for Alpaca.

Run twice per trading day (US Eastern time):
  * 9:30-11:00  -> DAY leg: sets the daytime long-short portfolio
  * 15:00-15:55 -> NIGHT leg: sets the overnight long-short portfolio
(With EXECUTION = "auction": before 9:28 with OPG orders and 15:00-15:49 with CLS orders.)

Steps: download recent daily bars -> split overnight/intraday returns -> build the same
ensemble signals as the backtest (nightday.py) -> estimate signal strength on the last
2 years -> solve the dollar- and beta-neutral, cost-aware optimisation -> convert target
weights to whole shares -> cancel open orders -> send only the difference vs. current
positions. Each order is logged with its decision price for implementation shortfall.

Safety: paper=True is hard-coded; SUBMIT_ORDERS=False (dry run) by default; shortability
is checked before every short. Never commit real API keys.
"""

# ==== PASTE YOUR ALPACA PAPER KEYS HERE (keep the quote marks) ====
import os
# Keys: taken from environment variables if set (GitHub Actions secrets), otherwise paste them here.
API_KEY    = os.getenv("ALPACA_API_KEY", "enter keys here")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY", "enter keys here")
# ===================================================================

SUBMIT_ORDERS = os.getenv("SUBMIT_ORDERS", "false").lower() == "true"  # False = dry run; True = send to PAPER account
CAPITAL_FRACTION = 1.0  # share of account equity the strategy may use
GROSS = 2.0             # 100% long + 100% short
CAP = 0.10              # max 10% of capital per stock
COST_BPS = 0.5          # cost assumption used by the optimiser (per side)
LOOKBACKS = (20, 60, 120, 250)
TRAIN_DAYS = 504        # window used to estimate how strong each signal is
EXECUTION = "market"    # "market" = regular market orders (use on Alpaca PAPER: its auction orders often expire)
                        # "auction" = market-on-open / market-on-close orders (the design for a live account)

UNIVERSE = [
    "AAPL", "ABBV", "ABT", "ACN", "ADBE", "AIG", "AMD", "AMGN", "AMT", "AMZN",
    "AVGO", "AXP", "BA", "BAC", "BK", "BKNG", "BLK", "BMY", "BRK.B", "C",
    "CAT", "CHTR", "CL", "CMCSA", "COF", "COP", "COST", "CRM", "CSCO", "CVS",
    "CVX", "DE", "DHR", "DIS", "DUK", "EMR", "F", "FDX", "GD", "GE",
    "GILD", "GM", "GOOGL", "GS", "HD", "HON", "IBM", "INTC", "INTU", "ISRG",
    "JNJ", "JPM", "KHC", "KO", "LIN", "LLY", "LMT", "LOW", "MA", "MCD",
    "MDLZ", "MDT", "MET", "META", "MMM", "MO", "MRK", "MS", "MSFT", "NEE",
    "NFLX", "NKE", "NVDA", "ORCL", "PEP", "PFE", "PG", "PM", "PYPL", "QCOM",
    "RTX", "SBUX", "SCHW", "SO", "SPG", "T", "TGT", "TMO", "TMUS", "TSLA",
    "TXN", "UNH", "UNP", "UPS", "USB", "V", "VZ", "WFC", "WMT", "XOM",
    "PLTR", "UBER",
]

import math
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestTradeRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

try:
    import cvxpy as cp
    HAVE_CVXPY = True
except Exception:
    HAVE_CVXPY = False

ET = ZoneInfo("America/New_York")
API_KEY, SECRET_KEY = API_KEY.strip(), SECRET_KEY.strip()
if "enter keys here" in (API_KEY, SECRET_KEY):
    raise ValueError("Paste your Alpaca paper API key and secret key at the top of this cell.")
data_client = StockHistoricalDataClient(API_KEY, SECRET_KEY)
trading = TradingClient(API_KEY, SECRET_KEY, paper=True)   # paper=True: never touches real money


# ----------------------------------------------------------------------------- helpers
def zscore(df):
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1), axis=0).clip(-3, 3)


def get_bars(symbols, days=900):
    end = datetime.now(ET) - timedelta(minutes=16)  # free plan: SIP data is 15 min delayed
    req = StockBarsRequest(symbol_or_symbols=symbols, timeframe=TimeFrame.Day,
                           start=end - timedelta(days=days), end=end,
                           adjustment=Adjustment.ALL, feed=DataFeed.SIP)
    df = data_client.get_stock_bars(req).df.reset_index()
    df["date"] = pd.to_datetime(df["timestamp"]).dt.tz_convert(ET).dt.normalize().dt.tz_localize(None)
    return df


def solve_weights(alpha, beta, wprev, cap, gross, cost):
    """max alpha.w - cost*|w - wprev|  s.t. sum w = 0, beta.w = 0, |w|<=cap, sum|w|<=gross"""
    n = len(alpha)
    ok = ~np.isnan(alpha) & ~np.isnan(beta)
    a, b = np.where(ok, alpha, 0.0), np.where(ok, beta, 0.0)
    ub = np.where(ok, cap, 0.0)
    if HAVE_CVXPY:
        w = cp.Variable(n)
        prob = cp.Problem(cp.Maximize(a @ w - cost * cp.norm1(w - wprev)),
                          [cp.sum(w) == 0, b @ w == 0, cp.abs(w) <= ub, cp.norm1(w) <= gross])
        prob.solve()
        if w.value is not None:
            return np.asarray(w.value).ravel()
    I, Z = np.eye(n), np.zeros((n, n))
    c = np.concatenate([-a, cost * np.ones(n), np.zeros(n)])
    A_ub = np.vstack([np.hstack([I, -I, Z]), np.hstack([-I, -I, Z]), np.hstack([I, Z, -I]),
                      np.hstack([-I, Z, -I]), np.concatenate([np.zeros(2 * n), np.ones(n)])[None, :]])
    b_ub = np.concatenate([wprev, -wprev, np.zeros(2 * n), [gross]])
    A_eq = np.vstack([np.concatenate([np.ones(n), np.zeros(2 * n)]), np.concatenate([b, np.zeros(2 * n)])])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[0, 0],
                  bounds=[(-u, u) for u in ub] + [(0, None)] * (2 * n), method="highs")
    return res.x[:n] if res.status == 0 else np.zeros(n)


# ----------------------------------------------------------------------------- 1. which leg?
now = datetime.now(ET)
clock = trading.get_clock()
mins = now.hour * 60 + now.minute
opens_today = clock.next_open.astimezone(ET).date() == now.date()
if EXECUTION == "auction":
    if not clock.is_open and opens_today and mins < 9 * 60 + 28:
        LEG, TIF = "day", TimeInForce.OPG     # morning: fills at the opening auction
    elif clock.is_open and 15 * 60 <= mins < 15 * 60 + 49:
        LEG, TIF = "night", TimeInForce.CLS   # afternoon: fills at the closing auction
    else:
        LEG, TIF = "night", None
        print("Outside the auction order windows (before 9:28 ET for DAY, 15:00-15:49 ET for NIGHT). Preview only.\n")
else:  # regular market orders, filled immediately while the market is open
    if clock.is_open and 9 * 60 + 30 <= mins < 11 * 60:
        LEG, TIF = "day", TimeInForce.DAY     # morning: set the daytime portfolio right after the open
    elif clock.is_open and 15 * 60 <= mins < 15 * 60 + 55:
        LEG, TIF = "night", TimeInForce.DAY   # afternoon: set the overnight portfolio just before the close
    else:
        LEG, TIF = "night", None
        print("Outside the market-order windows (9:30-11:00 ET for DAY, 15:00-15:55 ET for NIGHT). Preview only.\n")
print(f"Now {now:%Y-%m-%d %H:%M} ET -> leg: {LEG.upper()}")

# ----------------------------------------------------------------------------- 2. data
bars = get_bars(UNIVERSE + ["SPY"])
O = bars.pivot(index="date", columns="symbol", values="open")
C = bars.pivot(index="date", columns="symbol", values="close")
today = pd.Timestamp(now.date())
if LEG == "day" and today in O.index:
    # after the open today's bar already exists: the day signal must use data up to yesterday only
    O, C = O.drop(index=today), C.drop(index=today)
if LEG == "night" and today in C.index:
    # at 15:45 today's open is known but today's close is not: drop today's close
    C.loc[today] = np.nan
r_on = O / C.shift(1) - 1
r_id = C / O - 1
spy_on, spy_id = r_on.pop("SPY"), r_id.pop("SPY")
C = C.drop(columns="SPY")
syms = list(r_on.columns)

# ----------------------------------------------------------------------------- 3. signals (same as backtest)
sig = {}
for L in LOOKBACKS:
    mon = r_on.rolling(L, min_periods=int(L * .8)).mean()
    mid = r_id.rolling(L, min_periods=int(L * .8)).mean()
    sig.setdefault("N", []).extend([zscore(mon), zscore(zscore(mon) - zscore(mid.shift(1)))])
    sig.setdefault("D", []).extend([zscore(mid), zscore(zscore(mid) - zscore(mon))])
ens_N = sum(sig["N"]) / len(sig["N"])   # row t = info up to t (r_id up to t-1)
ens_D = sum(sig["D"]) / len(sig["D"])   # row t = info up to t
valid = C.ffill() > 5

if LEG == "night":
    z_all = zscore(ens_N.where(valid))
    fwd = r_on.shift(-1)                # signal at t predicts the overnight return into t+1
    beta_src, mkt = r_on, spy_on
else:
    z_all = zscore(ens_D.where(valid))
    fwd = r_id.shift(-1)                # signal at t-1 predicts the intraday return of t
    beta_src, mkt = r_id, spy_id

# signal strength (slope of next return on z) over the training window
zz, ff = z_all.iloc[-TRAIN_DAYS - 1:-1], fwd.iloc[-TRAIN_DAYS - 1:-1]
slope = ((zz * ff).sum(axis=1) / (zz * zz).sum(axis=1)).replace([np.inf, -np.inf], np.nan).mean()
beta = (beta_src.rolling(250, min_periods=120).cov(mkt).div(mkt.rolling(250, min_periods=120).var(), axis=0)).iloc[-1]
z_now = z_all.iloc[-1]
print(f"Signal strength (slope) for {LEG} leg: {slope*1e4:.2f} bp per z-unit")

# ----------------------------------------------------------------------------- 4. current positions
acct = trading.get_account()
equity = float(acct.equity) * CAPITAL_FRACTION
positions = {}
for p in trading.get_all_positions():
    q = abs(float(p.qty))
    positions[p.symbol] = -q if "short" in str(p.side).lower() else q
last_px = C.ffill().iloc[-1] if LEG == "day" else O.iloc[-1].drop("SPY", errors="ignore").fillna(C.ffill().iloc[-1])
wprev = np.array([positions.get(s, 0.0) * last_px.get(s, np.nan) / equity for s in syms])
wprev = np.nan_to_num(wprev)

# ----------------------------------------------------------------------------- 5. target portfolio
if not np.isfinite(slope) or slope <= 0:
    print("Signal stopped working in the training window -> leg switched OFF (target = flat).")
    w = np.zeros(len(syms))
else:
    w = solve_weights(slope * z_now.reindex(syms).values, beta.reindex(syms).values,
                      wprev, CAP, GROSS, COST_BPS * 1e-4)

target_sh = {s: int(math.floor(abs(wi) * equity / last_px[s])) * int(np.sign(wi))
             for s, wi in zip(syms, w) if abs(wi) > 1e-6 and last_px.get(s, 0) > 0}
tgt = pd.Series(w, index=syms)
print(f"\nEquity used: ${equity:,.0f}   longs: {(tgt>0).sum()}   shorts: {(tgt<0).sum()}   gross: {tgt.abs().sum():.2f}")
print(tgt[tgt != 0].sort_values().round(3).to_string())

# ----------------------------------------------------------------------------- 6. orders
orders = []
for s in sorted(set(positions) | set(target_sh)):
    cur, tar = int(positions.get(s, 0)), target_sh.get(s, 0)
    if cur == tar:
        continue
    if cur != 0 and tar != 0 and np.sign(cur) != np.sign(tar):
        # Alpaca rejects one order that flips long<->short: close now, open the new side next run
        orders.append((s, -cur, "close (flip deferred)"))
        continue
    orders.append((s, tar - cur, "adjust"))

log = pd.DataFrame(orders, columns=["symbol", "shares", "note"])
print(f"\n{len(log)} orders for the {LEG.upper()} leg:")
print(log.to_string(index=False) if len(log) else "  none")

if SUBMIT_ORDERS and TIF is not None and len(log):
    # cancel any still-open orders first (e.g. old auction orders) so nothing is doubled
    try:
        trading.cancel_orders()
        time.sleep(2)
    except Exception as e:
        print("Could not cancel open orders:", e)
    # decision price = last trade when we decide (benchmark for implementation shortfall)
    try:
        lt = data_client.get_stock_latest_trade(StockLatestTradeRequest(
            symbol_or_symbols=[o[0] for o in orders], feed=DataFeed.IEX))
        decision_px = {k: float(v.price) for k, v in lt.items()}
    except Exception as e:
        print("Could not fetch decision prices (IS will be blank):", e)
        decision_px = {}
    sent = []
    for s, q, note in orders:
        side = OrderSide.BUY if q > 0 else OrderSide.SELL
        try:
            if side == OrderSide.SELL and positions.get(s, 0) <= 0:
                a = trading.get_asset(s)
                if not (a.shortable and a.easy_to_borrow):
                    print(f"  skip {s}: not easy to borrow")
                    continue
            o = trading.submit_order(MarketOrderRequest(symbol=s, qty=abs(q), side=side, time_in_force=TIF))
            sent.append(dict(time=now, leg=LEG, symbol=s, qty=q, id=str(o.id), status=str(o.status),
                             decision_price=decision_px.get(s)))
        except Exception as e:
            print(f"  {s}: {e}")
        time.sleep(0.2)
    pd.DataFrame(sent).to_csv(f"orders_{now:%Y%m%d_%H%M}_{LEG}.csv", index=False)
    print(f"\nSent {len(sent)} {TIF.value.upper()} orders to the PAPER account.")
elif not SUBMIT_ORDERS:
    print("\nDry run: set SUBMIT_ORDERS = True to send these to your paper account.")
