"""
Run every backtest, robustness check and chart used in the investor deck.

Usage:  python run_research.py [path/to/night_day_daily.csv]
Outputs go to ./results (CSV tables, metrics.json, PNG charts).
"""
import json
import os
import pickle
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from scipy import stats

import nightday as nd

HERE = os.path.dirname(os.path.abspath(__file__))
# In the GitHub repo the scripts live in src/; data/ and results/ sit next to it.
ROOT = os.path.dirname(HERE) if os.path.basename(HERE) == "src" else HERE
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "night_day_daily.csv")
OUT = os.path.join(ROOT, "results")
CACHE = os.path.join(OUT, "cache")
os.makedirs(CACHE, exist_ok=True)

BASE = dict(cost_bps=0.5, selection="ensemble", turnover_aversion=1.0)

# ---- chart style (validated reference palette; thin marks, hairline grid) ----
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 200, "font.size": 11,
    "axes.edgecolor": GRID, "axes.labelcolor": TXT2, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlecolor": TXT, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": TXT2, "ytick.color": TXT2, "legend.frameon": False,
    "lines.linewidth": 2,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cached_bt(key, P, cfg=None, **kw):
    f = os.path.join(CACHE, f"{key}.pkl")
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    t = time.time()
    bt = nd.run_backtest(P, {**BASE, **(cfg or {})}, **kw)
    pickle.dump(bt, open(f, "wb"))
    print(f"  [{key}] {time.time() - t:.0f}s", flush=True)
    return bt


def fmt(m):
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in m.items()}


def main():
    P = nd.load_panel(DATA)
    r_on, r_id, s_on, s_id = nd.split_returns(P)
    spy = (1 + s_on) * (1 + s_id) - 1
    R = {}

    # ------------------------------------------------------------------ 0. data
    R["data"] = dict(symbols=int(r_on.shape[1]), start=str(r_on.index[0].date()),
                     end=str(r_on.index[-1].date()), days=int(len(r_on)))

    # --------------------------------------- 1. the market-level "night effect"
    s = pd.DataFrame({"Overnight only (close to open)": (1 + s_on.fillna(0)).cumprod(),
                      "Daytime only (open to close)": (1 + s_id.fillna(0)).cumprod(),
                      "Buy and hold": (1 + spy.fillna(0)).cumprod()}) * 10000
    R["spy_split"] = {k: round(float(v.iloc[-1] / 10000 - 1), 3) for k, v in s.items()}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for (k, v), c in zip(s.items(), [BLUE, ORANGE, GREY]):
        ax.plot(v.index, v, color=c, label=k, lw=1.8)
        ax.annotate(f"${v.iloc[-1]:,.0f}", (v.index[-1], v.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TXT)
    ax.set_title("SPY: $10,000 split into its night and day halves (2016-2026)")
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    ax.legend(loc="upper left")
    save(fig, "01_spy_night_vs_day.png")

    # ------------------------------------- 2. the tug of war in the cross-section
    valid = P["C"].shift(1) > 5
    sig = nd.build_signals(r_on, r_id, (20, 60, 120, 250))
    wN = nd.decile_weights(sig["N_on_250"], valid=valid)
    c2c = P["C"].pct_change()
    per = slice("2017-01-01", None)
    tow = {
        "Next night": (wN * r_on.fillna(0)).sum(axis=1).loc[per].mean() * 1e4,
        "Next day": (wN * r_id.fillna(0)).sum(axis=1).loc[per].mean() * 1e4,
        "Full 24h": (wN * c2c.fillna(0)).sum(axis=1).loc[per].mean() * 1e4,
    }
    R["tug_of_war_bp_per_day"] = {k: round(v, 2) for k, v in tow.items()}
    fig, ax = plt.subplots(figsize=(6.5, 4))
    cols = [BLUE, ORANGE, GREY]
    bars = ax.bar(list(tow), list(tow.values()), color=cols, width=0.55)
    ax.axhline(0, color=TXT2, lw=0.8)
    for b, v in zip(bars, tow.values()):
        ax.annotate(f"{v:+.1f} bp", (b.get_x() + b.get_width() / 2, v),
                    xytext=(0, 4 if v > 0 else -14), textcoords="offset points",
                    ha="center", fontsize=10, color=TXT)
    ax.set_title("Long best / short worst overnight stocks:\nwhere the profit is made (bp per day)")
    ax.set_ylabel("basis points per day")
    save(fig, "02_tug_of_war.png")

    # ------------------------------------------------------- 3. main backtest
    print("Running backtests...", flush=True)
    main_bt = cached_bt("main", P, return_weights=True)
    res = main_bt["res"]
    m = nd.metrics(res.net, spy)
    m_gross = nd.metrics(res.gross_ret, spy)
    spy_oos = spy.reindex(res.index)
    R["main"] = fmt(m)
    R["main_gross"] = fmt(m_gross)
    R["spy_same_period"] = fmt(nd.metrics(spy_oos))
    R["exposure"] = dict(
        avg_turnover_per_day=round(res.turnover.mean(), 2),
        avg_gross=round(res.gross_exposure.mean(), 2),
        avg_long_names=round(res.n_long.mean(), 1),
        avg_short_names=round(res.n_short.mean(), 1),
        cost_drag_ann=round(res.cost.mean() * 252, 4),
        borrow_drag_ann=round(res.borrow.mean() * 252, 4),
        night_contrib_ann=round(res.night.mean() * 252, 4),
        day_contrib_ann=round(res.day.mean() * 252, 4),
        avg_beta_day=round(res.beta_d.mean(), 3),
    )
    plan = main_bt["plan"]
    plan.to_csv(os.path.join(OUT, "walk_forward_plan_ensemble.csv"), index=False)

    eq = pd.DataFrame({"Night & Day (net of costs)": (1 + res.net).cumprod(),
                       "Before costs": (1 + res.gross_ret).cumprod(),
                       "S&P 500 (SPY)": (1 + spy_oos.fillna(0)).cumprod()}) * 10000
    eq.to_csv(os.path.join(OUT, "equity_curves.csv"))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ends = eq.iloc[-1].sort_values()
    offs = {k: o for k, o in zip(ends.index, [-7, 7, 0])}
    for (k, v), c, lw in zip(eq.items(), [BLUE, AQUA, ORANGE], [2.2, 1.2, 1.6]):
        ax.plot(v.index, v, color=c, lw=lw, label=k)
        ax.annotate(f"${v.iloc[-1]:,.0f}", (v.index[-1], v.iloc[-1]), xytext=(5, offs[k]),
                    textcoords="offset points", va="center", fontsize=9, color=TXT)
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    ax.set_title("Growth of $10,000, out-of-sample walk-forward (2019-2026)")
    ax.legend(loc="upper left")
    save(fig, "03_equity_curve.png")

    dd_s, _ = nd.drawdown(res.net)
    dd_b, _ = nd.drawdown(spy_oos.fillna(0))
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.fill_between(dd_b.index, -dd_b * 100, 0, color=ORANGE, alpha=0.25, lw=0, label="S&P 500 (SPY)")
    ax.plot(dd_s.index, -dd_s * 100, color=BLUE, lw=1.4, label="Night & Day")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_title("Drawdown from previous peak")
    ax.legend(loc="lower left")
    save(fig, "04_drawdown.png")

    yr = pd.DataFrame({"Night & Day": res.net.groupby(res.index.year).apply(lambda x: (1 + x).prod() - 1),
                       "S&P 500": spy_oos.fillna(0).groupby(spy_oos.index.year).apply(lambda x: (1 + x).prod() - 1)})
    yr.to_csv(os.path.join(OUT, "yearly_returns.csv"))
    R["yearly"] = {int(k): {c: round(float(v[c]), 4) for c in yr.columns} for k, v in yr.iterrows()}
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(yr))
    ax.bar(x - 0.2, yr.iloc[:, 0] * 100, 0.38, color=BLUE, label="Night & Day")
    ax.bar(x + 0.2, yr.iloc[:, 1] * 100, 0.38, color=ORANGE, label="S&P 500")
    ax.set_xticks(x, [str(i) for i in yr.index])
    ax.axhline(0, color=TXT2, lw=0.8)
    ax.set_ylim(min(-25, yr.min().min() * 100 - 5), yr.max().max() * 100 + 14)
    for xi, v in zip(x, yr.iloc[:, 0] * 100):
        ax.annotate(f"{v:+.0f}%", (xi - 0.2, v), xytext=(0, 3 if v >= 0 else -11),
                    textcoords="offset points", ha="center", fontsize=8, color=TXT)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_title("Calendar-year returns (2026 = year to date)")
    ax.legend(loc="upper right", ncol=2)
    save(fig, "05_yearly.png")

    # crisis windows
    crises = {"COVID crash (19 Feb - 23 Mar 2020)": ("2020-02-19", "2020-03-23"),
              "2022 bear market (3 Jan - 12 Oct 2022)": ("2022-01-03", "2022-10-12"),
              "2025 tariff shock (19 Feb - 8 Apr 2025)": ("2025-02-19", "2025-04-08")}
    R["crises"] = {}
    for k, (a, b) in crises.items():
        R["crises"][k] = dict(strategy=round(float((1 + res.net.loc[a:b]).prod() - 1), 4),
                              spy=round(float((1 + spy_oos.loc[a:b].fillna(0)).prod() - 1), 4))

    # ------------------------------------------------- 4. legs & diversification
    night_bt = cached_bt("night_only", P, legs=("night",))
    day_bt = cached_bt("day_only", P, legs=("day",))
    legs = pd.DataFrame({"Night only": night_bt["res"].net, "Day only": day_bt["res"].net,
                         "Night & Day": res.net})
    R["legs"] = {k: fmt({kk: nd.metrics(v)[kk] for kk in ["sharpe", "ann_return", "ann_vol", "max_drawdown"]})
                 for k, v in legs.items()}
    R["legs_corr"] = round(float(night_bt["res"].net.corr(day_bt["res"].net)), 3)

    # ------------------------------------------------------ 5. cost sensitivity
    cost_rows = []
    for c in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]:
        bt = main_bt if c == 0.5 else cached_bt(f"cost_{c}", P, dict(cost_bps=c))
        mm = nd.metrics(bt["res"].net, spy)
        cost_rows.append(dict(cost_bps=c, sharpe=mm["sharpe"], ann_return=mm["ann_return"],
                              max_drawdown=mm["max_drawdown"], turnover=bt["res"].turnover.mean()))
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(os.path.join(OUT, "cost_sensitivity.csv"), index=False)
    R["cost_sensitivity"] = cost_df.round(4).to_dict("records")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(cost_df.cost_bps, cost_df.sharpe, color=BLUE, marker="o", ms=7)
    for _, rw in cost_df.iterrows():
        ax.annotate(f"{rw.sharpe:.2f}", (rw.cost_bps, rw.sharpe), xytext=(6, 6),
                    textcoords="offset points", fontsize=9, color=TXT)
    ax.axvline(0.5, color=GREY, lw=0.8)
    ax.text(0.53, ax.get_ylim()[1] * 0.92, "base case", color=TXT2, fontsize=9)
    ax.axhline(0, color=TXT2, lw=0.8)
    ax.set_xlabel("trading cost per side (basis points)")
    ax.set_ylabel("Sharpe ratio (net)")
    ax.set_title("Sharpe ratio vs. trading cost assumption")
    save(fig, "06_cost_sensitivity.png")

    # --------------------------------------------------------------- 6. capacity
    aum = [25e3, 1e5, 2.5e5, 5e5, 1e6, 2.5e6, 5e6]
    cap_hi = nd.capacity_curve(main_bt, P, aum, Y=1.0)
    cap_lo = nd.capacity_curve(main_bt, P, aum, Y=0.5)
    cap = cap_hi.merge(cap_lo, on="aum", suffixes=("_conservative", "_auction"))
    cap.to_csv(os.path.join(OUT, "capacity.csv"), index=False)
    R["capacity"] = cap.round(4).to_dict("records")
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(cap.aum, cap.sharpe_auction, color=BLUE, marker="o", ms=7, label="Auction impact (Y = 0.5)")
    ax.plot(cap.aum, cap.sharpe_conservative, color=ORANGE, marker="o", ms=7, label="Conservative impact (Y = 1)")
    ax.set_xscale("log")
    ax.axhline(0, color=TXT2, lw=0.8)
    ax.axhline(m["sharpe"], color=GREY, lw=0.8)
    ax.text(aum[-1], m["sharpe"] + 0.1, "Sharpe before impact", color=TXT2, fontsize=9, ha="right")
    for _, rw in cap.iterrows():
        ax.annotate(f"{rw.sharpe_auction:.2f}", (rw.aum, rw.sharpe_auction), xytext=(5, 6),
                    textcoords="offset points", fontsize=9, color=TXT)
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v/1e6:g}M" if v >= 1e6 else f"${v/1e3:g}k"))
    ax.set_ylim(-3, 1.6)
    ax.set_xlabel("fund size (log scale)")
    ax.set_ylabel("Sharpe ratio after market impact")
    ax.set_title("Capacity: performance shrinks as the fund grows")
    ax.legend(loc="lower left")
    save(fig, "07_capacity.png")

    # ------------------------------------------------ 7. walk-forward diagnostics
    pb = cached_bt("pick_best", P, dict(selection="pick_best"))
    pplan = pb["plan"]
    pplan.to_csv(os.path.join(OUT, "walk_forward_plan_pick_best.csv"), index=False)
    wf = {}
    for leg in ("night", "day"):
        tr, te = pplan[f"{leg}_train_sr"], pplan[f"{leg}_test_sr_decile"]
        wf[leg] = dict(WFE=round(float(te.mean() / tr.mean()), 3),
                       consistency=round(float((te > 0).mean()), 3),
                       avg_train_sr=round(float(tr.mean()), 3), avg_test_sr=round(float(te.mean()), 3),
                       distinct_choices=int(pplan[f"{leg}_signal"].nunique()))
    R["walk_forward_pick_best"] = wf
    R["pick_best_vs_ensemble"] = dict(pick_best=fmt(nd.metrics(pb["res"].net, spy)), ensemble=fmt(m))

    # walk-forward design: rolling vs anchored vs window length vs re-fit frequency (week 4)
    wft = {}
    for key, name, cfg in [("main", "Rolling 2-year window (base)", None),
                           ("wf_anchored", "Anchored (all history so far)", dict(train_mode="anchored")),
                           ("wf_roll1y", "Rolling 1-year window", dict(train_days=252)),
                           ("wf_refit3m", "Rolling 2-year, re-fit every 3 months", dict(test_days=63))]:
        bt = main_bt if key == "main" else cached_bt(key, P, cfg)
        mm = nd.metrics(bt["res"].net)
        wft[name] = dict(sharpe=round(mm["sharpe"], 4), ann_return=round(mm["ann_return"], 4),
                         max_drawdown=round(mm["max_drawdown"], 4),
                         legs_switched_off=int((bt["plan"][["night_slope", "day_slope"]] <= 0).sum().sum()),
                         windows=int(len(bt["plan"])))
    R["walk_forward_types"] = wft

    # ----------------------------------------------------- 8. bias & robustness
    rob = {}
    lag = cached_bt("extra_lag1", P, dict(extra_lag=1))
    rob["Signals delayed 1 extra day (look-ahead check)"] = lag["res"].net
    P_ex = nd.load_panel(DATA, exclude=("LIN", "UBER", "PLTR"))
    rob["Only stocks listed for the full period"] = cached_bt("surv_full_hist", P_ex)["res"].net
    P_ex2 = nd.load_panel(DATA, exclude=("NVDA", "TSLA", "PLTR", "AVGO", "META", "AMD", "NFLX"))
    rob["Without the 7 biggest winners"] = cached_bt("surv_no_winners", P_ex2)["res"].net
    for k in (0.0, 0.5, 2.0):
        rob[f"Turnover penalty x{k:g}"] = cached_bt(f"kappa_{k}", P, dict(turnover_aversion=k))["res"].net
    vt = cached_bt("vol12", P, dict(vol_target=0.12))
    rob["Volatility target 12%"] = vt["res"].net
    rob_rows = [dict(test="Base case", **{kk: m[kk] for kk in ["sharpe", "ann_return", "ann_vol", "max_drawdown"]})]
    for k, v in rob.items():
        mm = nd.metrics(v)
        rob_rows.append(dict(test=k, **{kk: mm[kk] for kk in ["sharpe", "ann_return", "ann_vol", "max_drawdown"]}))
    rob_df = pd.DataFrame(rob_rows)
    rob_df.to_csv(os.path.join(OUT, "robustness.csv"), index=False)
    R["robustness"] = rob_df.round(4).to_dict("records")
    R["vol12"] = fmt(nd.metrics(vt["res"].net, spy))

    # subperiods
    sub = {}
    for a, b in [("2019", "2020"), ("2021", "2022"), ("2023", "2024"), ("2025", "2026")]:
        mm = nd.metrics(res.net.loc[a:b])
        sub[f"{a}-{b}"] = dict(sharpe=round(mm["sharpe"], 3), ann_return=round(mm["ann_return"], 4))
    R["subperiods"] = sub

    # ------------------------------------------------- 9. multiple-testing check
    rows = []
    for k, v in sig.items():
        fwd = r_on if k.startswith("N_") else r_id
        g = (nd.decile_weights(v, valid=valid) * fwd.fillna(0)).sum(axis=1).loc["2017":]
        g = g - 4 * 0.5e-4  # net of base-case cost, stand-alone leg
        t = g.mean() / g.std() * np.sqrt(len(g))
        rows.append(dict(signal=k, sharpe=nd.sharpe(g), t=t, p=2 * (1 - stats.norm.cdf(abs(t)))))
    mt = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    M = len(mt)
    mt["bonferroni"] = mt.p < 0.05 / M
    k_ = np.arange(1, M + 1)
    bh_ok = mt.p <= k_ * 0.05 / M
    by_ok = mt.p <= k_ * 0.05 / (M * np.sum(1 / k_))
    mt["BH"] = k_ <= (np.max(np.where(bh_ok)[0]) + 1 if bh_ok.any() else 0)
    mt["BY"] = k_ <= (np.max(np.where(by_ok)[0]) + 1 if by_ok.any() else 0)
    mt.to_csv(os.path.join(OUT, "multiple_testing.csv"), index=False)
    R["multiple_testing"] = dict(tested=M, raw_5pct=int((mt.p < 0.05).sum()),
                                 bonferroni=int(mt.bonferroni.sum()), BH=int(mt.BH.sum()),
                                 BY=int(mt.BY.sum()),
                                 ensemble_rows=mt[mt.signal.str.endswith("ens")].round(4).to_dict("records"))

    # placebo: shuffle which stock gets which signal each day
    rng = np.random.default_rng(7)
    zN = nd.zscore(sig["N_ens"].where(valid)).loc["2019":]
    zD = nd.zscore(sig["D_ens"].where(valid)).loc["2019":]
    on, idd = r_on.loc["2019":].fillna(0), r_id.loc["2019":].fillna(0)

    def combo_sr(a, b):
        g = (nd.decile_weights(a) * on).sum(axis=1) + (nd.decile_weights(b) * idd).sum(axis=1)
        return nd.sharpe(g)

    actual = combo_sr(zN, zD)
    null = []
    for _ in range(200):
        pa = zN.apply(lambda r: pd.Series(rng.permutation(r.values), index=r.index), axis=1)
        pb_ = zD.apply(lambda r: pd.Series(rng.permutation(r.values), index=r.index), axis=1)
        null.append(combo_sr(pa, pb_))
    null = np.array(null)
    R["placebo"] = dict(actual_gross_sr=round(actual, 3), null_mean=round(float(null.mean()), 3),
                        null_95pct=round(float(np.percentile(null, 95)), 3),
                        share_null_above_actual=float((null >= actual).mean()))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.hist(null, bins=30, color=GREY, alpha=0.8, label="200 random stock picks")
    ax.axvline(actual, color=BLUE, lw=2.2, label=f"Our signal: {actual:.2f}")
    ax.set_xlabel("Sharpe ratio before costs (2019-2026)")
    ax.set_title("Placebo test: is it skill or luck?")
    ax.legend(loc="upper left")
    save(fig, "08_placebo.png")

    # ----------------------------------------------- 10. small-account practicality
    last = P["C"].iloc[-1].dropna()
    R["prices"] = dict(n_above_500=int((last > 500).sum()), n_above_1000=int((last > 1000).sum()),
                       max_price=round(float(last.max()), 2), max_symbol=str(last.idxmax()))

    # latest positions (for the "what we hold" slide)
    Wd = main_bt["W_d"].iloc[-1]
    R["latest_day_positions"] = {k: round(float(v), 3) for k, v in Wd[Wd != 0].sort_values().items()}
    Wn = main_bt["W_n"].iloc[-1]
    R["latest_night_positions"] = {k: round(float(v), 3) for k, v in Wn[Wn != 0].sort_values().items()}

    json.dump(R, open(os.path.join(OUT, "metrics.json"), "w"), indent=2, default=str)
    print(json.dumps(R, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
