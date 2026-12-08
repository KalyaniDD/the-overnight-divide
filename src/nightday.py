"""
Night & Day: a market-neutral overnight/intraday long-short strategy.

Core idea (Lou, Polk & Skouras, JFE 2019 "A tug of war"):
  * Each stock's return splits into an OVERNIGHT part (prev close -> open) and an
    INTRADAY part (open -> close).
  * Different investor groups trade in each half, so each half shows its own
    persistent pattern, and the two halves pull against each other.

Strategy:
  * NIGHT leg: at the close, go long stocks with strong past overnight returns and
    short the weakest; exit at the next open.
  * DAY leg: at the open, go long stocks with strong past intraday returns and
    short the weakest; exit at the close.
  * Each transition (open / close) is solved as one convex optimisation that nets
    the two legs and skips trades that are not worth their cost (turnover
    penalty), subject to dollar- and beta-neutrality, position caps and a gross
    leverage limit.
  * Signal settings are picked by rolling walk-forward testing (no peeking).

Timing convention for trading day t:
  night period N_t : close(t-1) -> open(t),  return r_on[t]
  day   period D_t : open(t)    -> close(t), return r_id[t]
  N_t weights are decided at ~15:45 on day t-1 using r_on up to t-1 and r_id up to t-2.
  D_t weights are decided at ~09:15 on day t   using r_on and r_id up to t-1.

Portfolio optimisation uses CVXPY when installed (as in the course) and falls
back to scipy's HiGHS linear-programming solver (identical problem) otherwise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog

try:  # course tool; optional
    import cvxpy as cp
    HAVE_CVXPY = True
except Exception:  # pragma: no cover
    HAVE_CVXPY = False

BENCH = ["SPY", "QQQ"]

DEFAULTS = dict(
    cost_bps=1.0,          # cost per unit traded per side (auction execution, fees)
    borrow_bps_yr=30.0,    # stock-borrow fee on shorts held overnight (% p.a. in bps)
    gross=2.0,             # gross leverage (100% long + 100% short), Reg T compliant
    cap=0.10,              # max |weight| per stock (10% of capital)
    turnover_aversion=1.0, # multiplier on the cost term in the optimiser
    vol_target=None,       # e.g. 0.12 -> scale exposure down when realised vol is high
    min_price=5.0,
    train_days=504,        # walk-forward: 2-year rolling training window
    test_days=126,         # walk-forward: re-select every 6 months
    oos_start="2019-01-01",
    lookbacks=(20, 60, 120, 250),
    extra_lag=0,           # robustness: delay signals by extra days (look-ahead test)
    selection="ensemble",  # "ensemble" (average all variants) or "pick_best" (walk-forward pick)
    train_mode="rolling",  # "rolling" (fixed 2-year window) or "anchored" (all history so far)
)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_panel(path: str, exclude: tuple = ()):
    d = pd.read_csv(path, parse_dates=["date"])
    spy = d[d.symbol == "SPY"].set_index("date").sort_index()
    d = d[~d.symbol.isin(BENCH + list(exclude))]
    O = d.pivot(index="date", columns="symbol", values="open")
    C = d.pivot(index="date", columns="symbol", values="close")
    V = d.pivot(index="date", columns="symbol", values="volume")
    spy = spy.reindex(O.index)
    return dict(O=O, C=C, V=V, spy=spy)


def split_returns(P):
    O, C, spy = P["O"], P["C"], P["spy"]
    r_on = O / C.shift(1) - 1
    r_id = C / O - 1
    s_on = spy.open / spy.close.shift(1) - 1
    s_id = spy.close / spy.open - 1
    return r_on, r_id, s_on, s_id


def zscore(df):
    m = df.mean(axis=1)
    s = df.std(axis=1)
    z = df.sub(m, axis=0).div(s, axis=0)
    return z.clip(-3, 3)


# ----------------------------------------------------------------------------
# Signals (all aligned to the period they are used for -> no look-ahead)
# ----------------------------------------------------------------------------
def build_signals(r_on, r_id, lookbacks, extra_lag=0):
    """Return dict name -> DataFrame of raw signals aligned to the trading period.

    Night signals index t are used for N_t (decided at close t-1).
    Day   signals index t are used for D_t (decided at open t).
    """
    sig = {}
    k = extra_lag
    for L in lookbacks:
        mp = int(L * 0.8)
        mon = r_on.rolling(L, min_periods=mp).mean()
        mid = r_id.rolling(L, min_periods=mp).mean()
        # Night: overnight continuation, plus cross-period reversal in the combo
        sig[f"N_on_{L}"] = mon.shift(1 + k)
        sig[f"N_combo_{L}"] = zscore(mon.shift(1 + k)) - zscore(mid.shift(2 + k))
        # Day: intraday continuation, plus cross-period reversal in the combo
        sig[f"D_id_{L}"] = mid.shift(1 + k)
        sig[f"D_combo_{L}"] = zscore(mid.shift(1 + k)) - zscore(mon.shift(1 + k))
    # Ensembles: average z-score of every variant of a leg (no parameter picking)
    for leg in ("N", "D"):
        zs = [zscore(v) for kk, v in sig.items() if kk.startswith(leg + "_")]
        sig[f"{leg}_ens"] = sum(zs) / len(zs)
    return sig


def rolling_beta(r, m, L=250):
    cov = r.rolling(L, min_periods=120).cov(m)
    var = m.rolling(L, min_periods=120).var()
    return cov.div(var, axis=0)


# ----------------------------------------------------------------------------
# Quick decile simulation (used for walk-forward selection & research tables)
# ----------------------------------------------------------------------------
def decile_weights(sig, q=0.1, valid=None):
    s = sig.where(valid) if valid is not None else sig
    r = s.rank(axis=1, pct=True)
    L = (r > 1 - q).astype(float)
    S = (r <= q).astype(float)
    return L.div(L.sum(axis=1), axis=0).fillna(0) - S.div(S.sum(axis=1), axis=0).fillna(0)


def leg_returns(sig, fwd, cost_bps, q=0.1, valid=None):
    """Stand-alone leg: enter and exit every period (4 units of turnover/day)."""
    w = decile_weights(sig, q, valid)
    gross = (w * fwd.fillna(0)).sum(axis=1)
    turnover = 2 * w.abs().sum(axis=1)  # in + out
    return gross - cost_bps * 1e-4 * turnover


def sharpe(x):
    x = pd.Series(x).dropna()
    return np.nan if x.std() == 0 or len(x) < 20 else x.mean() / x.std() * np.sqrt(252)


# ----------------------------------------------------------------------------
# Walk-forward selection
# ----------------------------------------------------------------------------
def walk_forward(sig, r_on, r_id, valid, cfg):
    """Rolling walk-forward: every `test_days`, pick the best night and day signal
    (net Sharpe on the previous `train_days`) and record the alpha scale (slope of
    next-period return on the signal z-score) estimated on the same window."""
    mode = cfg.get("selection", "ensemble")
    if mode == "ensemble":
        names_n, names_d = ["N_ens"], ["D_ens"]
    else:  # pick the best single variant each window
        names_n = [k for k in sig if k.startswith("N_") and k != "N_ens"]
        names_d = [k for k in sig if k.startswith("D_") and k != "D_ens"]
    legret = {k: leg_returns(sig[k], r_on if k.startswith("N_") else r_id,
                             cfg["cost_bps"], valid=valid) for k in names_n + names_d}
    dates = r_on.index
    start = dates.searchsorted(pd.Timestamp(cfg["oos_start"]))
    plan = []
    i = start
    while i < len(dates):
        if cfg.get("train_mode", "rolling") == "anchored":
            tr = slice(dates[0], dates[i - 1])          # growing window from the start
        else:
            tr = slice(dates[max(0, i - cfg["train_days"])], dates[i - 1])  # fixed-length rolling window
        te_end = min(i + cfg["test_days"], len(dates)) - 1
        row = dict(test_start=dates[i], test_end=dates[te_end])
        for leg, names, fwd in (("night", names_n, r_on), ("day", names_d, r_id)):
            srs = {k: sharpe(legret[k].loc[tr]) for k in names}
            best = max(srs, key=lambda k: -np.inf if np.isnan(srs[k]) else srs[k])
            z = zscore(sig[best].where(valid)).loc[tr]
            f = fwd.loc[tr]
            # cross-sectional slope of next return on z, averaged over the window
            num = (z * f).sum(axis=1)
            den = (z * z).sum(axis=1)
            slope = (num / den).replace([np.inf, -np.inf], np.nan).mean()
            row[f"{leg}_signal"] = best
            row[f"{leg}_train_sr"] = srs[best]
            row[f"{leg}_slope"] = slope
            row[f"{leg}_test_sr_decile"] = sharpe(legret[best].loc[dates[i]:dates[te_end]])
        plan.append(row)
        i += cfg["test_days"]
    return pd.DataFrame(plan), legret


# ----------------------------------------------------------------------------
# Optimiser: one convex problem per transition
#   max  alpha.w - k * c * ||w - w_prev||_1
#   s.t. sum(w) = 0, beta.w = 0, |w_i| <= cap, ||w||_1 <= gross
# ----------------------------------------------------------------------------
def solve_weights(alpha, beta, wprev, cap, gross, cost, kappa, use_cvxpy=False):
    n = len(alpha)
    tradable = ~np.isnan(alpha) & ~np.isnan(beta)
    a = np.where(tradable, alpha, 0.0)
    b = np.where(tradable, beta, 0.0)
    ub = np.where(tradable, cap, 0.0)
    lam = kappa * cost

    if use_cvxpy and HAVE_CVXPY:
        w = cp.Variable(n)
        obj = cp.Maximize(a @ w - lam * cp.norm1(w - wprev))
        cons = [cp.sum(w) == 0, b @ w == 0, cp.abs(w) <= ub, cp.norm1(w) <= gross]
        cp.Problem(obj, cons).solve()
        return np.asarray(w.value).ravel()

    # Same problem as a linear programme. Variables x = [w, u, s]:
    # u_i >= |w_i - wprev_i|,  s_i >= |w_i|
    c_vec = np.concatenate([-a, lam * np.ones(n), np.zeros(n)])
    I = np.eye(n)
    Z = np.zeros((n, n))
    A_ub = np.vstack([
        np.hstack([I, -I, Z]),            #  w - u <= wprev
        np.hstack([-I, -I, Z]),           # -w - u <= -wprev
        np.hstack([I, Z, -I]),            #  w - s <= 0
        np.hstack([-I, Z, -I]),           # -w - s <= 0
        np.concatenate([np.zeros(2 * n), np.ones(n)])[None, :],  # sum s <= gross
    ])
    b_ub = np.concatenate([wprev, -wprev, np.zeros(2 * n), [gross]])
    A_eq = np.vstack([
        np.concatenate([np.ones(n), np.zeros(2 * n)]),
        np.concatenate([b, np.zeros(2 * n)]),
    ])
    b_eq = np.zeros(2)
    bounds = [(-u, u) for u in ub] + [(0, None)] * (2 * n)
    res = linprog(c_vec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")
    if res.status != 0:
        return np.zeros(n)
    w = res.x[:n]
    w[np.abs(w) < 1e-9] = 0.0
    return w


# ----------------------------------------------------------------------------
# Full backtest
# ----------------------------------------------------------------------------
def run_backtest(P, cfg=None, legs=("night", "day"), plan=None, return_weights=False):
    cfg = {**DEFAULTS, **(cfg or {})}
    r_on, r_id, s_on, s_id = split_returns(P)
    C = P["C"]
    syms = list(r_on.columns)
    valid = (C.shift(1) > cfg["min_price"])  # tradable universe at decision time
    sig = build_signals(r_on, r_id, cfg["lookbacks"], cfg["extra_lag"])
    if plan is None:
        plan, _ = walk_forward(sig, r_on, r_id, valid, cfg)

    beta_n = rolling_beta(r_on, s_on).shift(1)  # known at decision time
    beta_d = rolling_beta(r_id, s_id).shift(1)

    dates = r_on.index
    start = dates.searchsorted(plan.test_start.iloc[0])
    cost = cfg["cost_bps"] * 1e-4
    borrow = cfg["borrow_bps_yr"] * 1e-4 / 252

    # pre-compute alpha frames per plan row
    n = len(syms)
    w_prev = np.zeros(n)
    recs, W_n, W_d = [], {}, {}
    pnl_hist = []
    p_idx = 0
    zs_cache = {}

    def alpha_for(leg, t):
        row = plan.iloc[p_idx]
        name, slope = row[f"{leg}_signal"], row[f"{leg}_slope"]
        if leg not in legs or not np.isfinite(slope) or slope <= 0:
            return np.full(n, np.nan)  # leg switched off -> flat in that period
        if name not in zs_cache:
            zs_cache[name] = zscore(sig[name].where(valid))
        return slope * zs_cache[name].loc[t].values

    for i in range(start, len(dates)):
        t = dates[i]
        while p_idx + 1 < len(plan) and t >= plan.test_start.iloc[p_idx + 1]:
            p_idx += 1

        # exposure scaling (volatility targeting on realised, unscaled-gross pnl)
        scale = 1.0
        if cfg["vol_target"] and len(pnl_hist) >= 60:
            rv = np.std(pnl_hist[-60:]) * np.sqrt(252)
            scale = float(np.clip(cfg["vol_target"] / max(rv, 1e-6), 0.25, 1.0))
        G, cap = cfg["gross"] * scale, cfg["cap"] * scale

        # ---- night period N_t: weights were chosen at close t-1 (w_prev)
        wN = w_prev
        on = np.nan_to_num(r_on.loc[t].values)
        g_n = wN @ on
        bor = borrow * np.abs(wN[wN < 0]).sum()

        # ---- open transition: choose day weights
        aD = alpha_for("day", t)
        if np.all(np.isnan(aD)):  # day leg disabled -> flat during the day
            wD = np.zeros(n)
        else:
            wD = solve_weights(aD, beta_d.loc[t].values, wN, cap, G, cost, cfg["turnover_aversion"])
        to_open = np.abs(wD - wN).sum()
        idr = np.nan_to_num(r_id.loc[t].values)
        g_d = wD @ idr

        # ---- close transition: choose night weights for N_{t+1}
        if i + 1 < len(dates):
            t1 = dates[i + 1]
            aN = alpha_for("night", t1)
            if np.all(np.isnan(aN)):
                wN1 = np.zeros(n)
            else:
                wN1 = solve_weights(aN, beta_n.loc[t1].values, wD, cap, G, cost, cfg["turnover_aversion"])
        else:
            wN1 = np.zeros(n)
        to_close = np.abs(wN1 - wD).sum()

        tc = cost * (to_open + to_close)
        net = g_n + g_d - tc - bor
        recs.append(dict(date=t, night=g_n, day=g_d, cost=tc, borrow=bor, net=net,
                         gross_ret=g_n + g_d, turnover=to_open + to_close,
                         gross_exposure=np.abs(wD).sum(), n_long=(wD > 0).sum(),
                         n_short=(wD < 0).sum(), beta_d=beta_d.loc[t].fillna(0).values @ wD,
                         scale=scale))
        pnl_hist.append((g_n + g_d) / max(scale, 1e-6))
        if return_weights:
            W_n[t] = wN
            W_d[t] = wD
        w_prev = wN1

    res = pd.DataFrame(recs).set_index("date")
    out = dict(res=res, plan=plan, cfg=cfg)
    if return_weights:
        out["W_n"] = pd.DataFrame(W_n, index=syms).T
        out["W_d"] = pd.DataFrame(W_d, index=syms).T
    return out


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def drawdown(r):
    eq = (1 + r).cumprod()
    hwm = eq.cummax()
    return 1 - eq / hwm, eq


def metrics(r, bench=None, rf=0.0):
    """Performance statistics. Note: Sharpe is computed on returns as given (rf = 0).
    Night & Day returns are already excess returns (self-financing long-short, no interest
    credited on cash), so this is the right Sharpe for it; for SPY it slightly flatters SPY."""
    r = r.dropna()
    ann = r.mean() * 252
    vol = r.std() * np.sqrt(252)
    sr = ann / vol if vol > 0 else np.nan
    T = len(r) / 252
    sr_se = np.sqrt((1 + 0.5 * sr ** 2) / T)  # week 2: asymptotic SE of Sharpe
    dd, eq = drawdown(r)
    mdd = dd.max()
    # longest time underwater (trading days)
    uw = (dd > 0).astype(int)
    longest = (uw.groupby((uw == 0).cumsum()).cumsum()).max()
    # standard downside deviation: sqrt(mean(min(r, 0)^2)), annualised (target return = 0)
    downside = np.sqrt((np.minimum(r, 0) ** 2).mean()) * np.sqrt(252)
    m = dict(
        ann_return=ann, cagr=eq.iloc[-1] ** (1 / T) - 1, ann_vol=vol, sharpe=sr,
        sharpe_se=sr_se, sortino=ann / downside if downside > 0 else np.nan,
        max_drawdown=mdd, longest_underwater_days=int(longest),
        calmar=ann / mdd if mdd > 0 else np.nan, skew=r.skew(), kurtosis=r.kurt(),
        hit_rate=(r > 0).mean(), worst_day=r.min(), best_day=r.max(),
        t_stat=r.mean() / r.std() * np.sqrt(len(r)), years=T,
    )
    if bench is not None:
        b = bench.reindex(r.index).fillna(0)
        X = np.vstack([np.ones(len(b)), b.values]).T
        coef, *_ = np.linalg.lstsq(X, r.values, rcond=None)
        resid = r.values - X @ coef
        m.update(alpha_ann=coef[0] * 252, beta=coef[1],
                 info_ratio=coef[0] / resid.std() * np.sqrt(252),
                 corr_bench=np.corrcoef(r.values, b.values)[0, 1])
    return m


# ----------------------------------------------------------------------------
# Capacity: square-root market-impact model on auction volume
# ----------------------------------------------------------------------------
def capacity_curve(bt, P, aum_grid, open_share=0.015, close_share=0.08, Y=1.0, max_part=0.10,
                   slip_floor_bps=0.4):
    """Re-price a finished backtest at larger fund sizes.

    * Market impact per trade (fraction of value) = Y * sigma_daily * sqrt(Q / ADV$)
      (square-root law on 20-day average dollar volume). The base cost already
      contains `slip_floor_bps` of slippage, so only impact ABOVE that floor is
      charged extra (no double counting for small trades).
    * Liquidity limit: we should not be more than `max_part` (10%) of the expected
      auction volume. Auctions are assumed to print ~1.5% (open) and ~8% (close) of
      daily volume. We report the share of trades that would break this limit.
    """
    W_n, W_d = bt["W_n"], bt["W_d"]
    C, V = P["C"], P["V"]
    dv = (C * V).rolling(20, min_periods=10).mean().shift(1).reindex(W_d.index)[W_d.columns]
    sig = C.pct_change().rolling(20, min_periods=10).std().shift(1).reindex(W_d.index)[W_d.columns]
    d_open = (W_d - W_n).abs()
    d_close = (W_n.shift(-1).fillna(0) - W_d).abs()
    base = bt["res"]["net"]
    out = []
    for A in aum_grid:
        fl = slip_floor_bps * 1e-4
        imp_o = ((Y * sig * np.sqrt(d_open * A / dv) - fl).clip(lower=0) * d_open).sum(axis=1)
        imp_c = ((Y * sig * np.sqrt(d_close * A / dv) - fl).clip(lower=0) * d_close).sum(axis=1)
        net = base - imp_o.fillna(0) - imp_c.fillna(0)
        part_o = (d_open * A) / (open_share * dv)
        part_c = (d_close * A) / (close_share * dv)
        trades_o = part_o[d_open > 1e-6].stack()
        trades_c = part_c[d_close > 1e-6].stack()
        out.append(dict(aum=A, ann_return=net.mean() * 252, sharpe=sharpe(net),
                        extra_impact_bps_day=(imp_o + imp_c).mean() * 1e4,
                        open_part_p95=float(trades_o.quantile(0.95)),
                        close_part_p95=float(trades_c.quantile(0.95)),
                        share_trades_over_limit=float(pd.concat([trades_o, trades_c]).gt(max_part).mean())))
    return pd.DataFrame(out)
