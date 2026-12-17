"""把本看板的量化数据整理成给 AI 的快照：四大指数放在同一份里，另含避险板块与个股、跨境、汇率等。
计算全部复用 analytics.py，输入与「指数分析」页一致，所以数字应与页面相同。"""
import json
from datetime import date

import numpy as np
import pandas as pd

import analytics as an
import config
import fetchers
import freshness
import loaders

FACTORS = ["f1", "f2", "f3", "f4", "f5", "f6", "f7"]
FACTOR_LEGEND = {
    "f1": "避险板块风格: 防御板块跑赢大盘=-1, 跑输=+1",
    "f2": "ETF资金: 宽基ETF 5日净申购温和流入=+1, 温和流出=-1, 极端大额(政策资金)=0",
    "f3": "期指持仓: 空单性质 + 基差变化 + 价仓动向的合力",
    "f4": "融资融券: 融资买入占比与余额同步升=+1, 同步降=-1, 过热时不给+1",
    "f5": "均线: 多头排列=+1, 空头排列=-1",
    "f6": "跨境资金与利率: 背离收敛(偏宽基)=+1, 背离延续(偏防御)=-1",
    "f7": "汇率(美元兑人民币): 下行趋势(人民币升值)=+1, 上行趋势(贬值)=-1",
}
ROLE = {"defensive": "防御", "optional": "可选", "cyclical": "周期对照"}
EMPTY = pd.Series(dtype=float, index=pd.DatetimeIndex([]))


# ───────────── 小工具 ─────────────
def _num(x):
    """任意标量 -> JSON 可用值；缺失/无穷 -> None。"""
    if x is None or isinstance(x, str):
        return x
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if pd.isna(x):
        return None
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        if not np.isfinite(x):
            return None
        x = round(float(x), 4)
        return int(x) if x.is_integer() else x
    if isinstance(x, date):
        return str(pd.Timestamp(x).date())
    return str(x)


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return _num(x)


def _dumps(x, level=0) -> str:
    """紧凑但可读的 JSON：表格的每一行占一行。"""
    pad = " " * level
    if isinstance(x, dict) and any(isinstance(v, (dict, list)) for v in x.values()):
        body = ",\n".join(f"{pad} {json.dumps(k, ensure_ascii=False)}: {_dumps(v, level + 1)}" for k, v in x.items())
        return "{\n" + body + "\n" + pad + "}"
    if isinstance(x, list) and any(isinstance(v, (dict, list)) for v in x):
        body = ",\n".join(f"{pad} {_dumps(v, level + 1)}" for v in x)
        return "[\n" + body + "\n" + pad + "]"
    return json.dumps(x, ensure_ascii=False)


def _pct(x):
    """小数 -> 百分数（1.5 表示 1.5%）。"""
    return None if x is None or pd.isna(x) else float(x) * 100


def _table(columns, rows):
    return {"columns": list(columns), "rows": [list(r) for r in rows]}


def _frame(df, pct_cols=(), index_name=None):
    """DataFrame -> 表；pct_cols 里的小数换成百分数，列名加 (%)。空表返回 None。"""
    if df is None or len(df) == 0:
        return None
    if index_name:
        df = df.rename_axis(index_name).reset_index()
    cols = list(df.columns)
    return _table([f"{c}(%)" if c in pct_cols else str(c) for c in cols],
                  [[_pct(v) if c in pct_cols else v for c, v in zip(cols, row)]
                   for row in df.itertuples(index=False, name=None)])


def _ret(series: pd.Series, asof, n: int):
    s = series.dropna()
    s = s[s.index <= asof]
    return s.iloc[-1] / s.iloc[-1 - n] - 1 if len(s) > n else np.nan


def _since(series: pd.Series, freq: str):
    """相对上一周/月最后一个值的变化。"""
    first = series.index[an.period_mask(series.index, series.index[-1], freq)][0]
    prior = series[series.index < first]
    return series.iloc[-1] - prior.iloc[-1] if len(prior) else np.nan


class _Notes:
    """记录缺失或出错的部分，写进快照并提示给用户，而不是悄悄漏掉。"""

    def __init__(self):
        self.missing = []

    def add(self, label):
        if label not in self.missing:
            self.missing.append(label)

    def run(self, label, fn, default=None):
        try:
            return fn()
        except Exception as e:  # noqa
            self.add(f"{label}（出错：{type(e).__name__}: {str(e)[:80]}）")
            return default


# ───────────── 各部分 ─────────────
def _index_context(nm, info, ctx, notes):
    """与 views/dashboard.py 的预计算一致。"""
    asof, cls = ctx["asof"], ctx["idx_close"][info["code"]]
    c = {"cls": cls, "mg": pd.DataFrame(), "mg_sum": {}, "etf": None, "tot": None, "etf_f": EMPTY,
         "dbal": EMPTY, "basis": pd.DataFrame(), "hf": pd.DataFrame(), "spot_lag": False,
         "etf_s": pd.DataFrame(), "mar_s": pd.DataFrame(), "fut_s": EMPTY}
    flow, aum, codes = ctx["flow"], ctx["aum"], config.ETF_GROUPS[nm]

    def etf():
        c["etf"] = an.etf_group_indicators(flow, aum, ctx["etf_amount"], codes, asof)
        c["etf_f"] = an.etf_group_flow_series(flow, codes)
        c["etf_s"] = an.etf_factor_series(an.etf_group_norm_series(flow, aum, codes, asof))

    if flow is not None:
        notes.run(f"{nm} ETF资金", etf)

    def margin():
        cons = ctx["cons"]
        members = cons.loc[cons["index_code"] == info["code"], "code"].tolist()
        if members and len(ctx["margin"]):
            c["mg"] = an.margin_group(ctx["margin"], members, loaders.load_panel(members, "amount", tail=500))
            if len(c["mg"]):
                c["mg_sum"] = an.margin_summary(c["mg"], asof)
                c["dbal"] = c["mg"]["dbal"]
                c["mar_s"] = an.margin_factor_series(c["mg"], asof)

    if len(ctx["cons"]):
        notes.run(f"{nm} 融资融券", margin)

    def futures():
        tot = an.rank_totals(ctx["rank"], info["fut"])
        tot = tot[tot.index <= asof]
        if tot.empty:
            return
        c["tot"] = tot
        fdaily = ctx["fdaily"]
        if len(fdaily):
            c["basis"] = an.basis_series(fdaily, cls, info["fut"])
        c["hf"], c["spot_lag"] = an.aligned_hedge_frame(tot, cls, info["mult"], c["etf_f"], c["dbal"],
                                                        config.HEDGE, asof)
        var = fdaily[fdaily["variety"] == info["fut"]] if len(fdaily) else pd.DataFrame()
        c["fut_s"] = an.futures_factor_series(c["hf"], c["basis"], var, cls, asof)

    if len(ctx["rank"]):
        notes.run(f"{nm} 期指持仓", futures)

    is50 = info["code"] == "000016"
    for key, lag in (("ov", False), ("ov_bt", True)):
        c[key] = notes.run(f"{nm} 综合信号", lambda: an.overview_index_history(
            cls, ctx["sec_style"], c["etf_s"], c["fut_s"], c["mar_s"], ctx["cb"], is_sse50=is50, asof=asof,
            lag_t1=lag, fx_df=ctx["fx"]), pd.DataFrame())
    c["is50"] = is50
    return c


def _overview_row(nm, c, asof):
    cls = c["cls"]
    r = an.period_returns(cls, asof)
    base = [nm, r["close"], _pct(r["day"]), _pct(r["wtd"]), _pct(r["mtd"]),
            _pct(_ret(cls, asof, 5)), _pct(_ret(cls, asof, 20))]
    if not len(c["ov"]):
        return base + [None] * (len(FACTORS) + 4) + ["无数据"]
    last = c["ov"].iloc[-1]
    flags = []
    mar, etf = c["mar_s"], c["etf_s"]
    if len(mar) and bool(mar["overheated"].iloc[-1]):
        flags.append("融资买入占比≥85%分位(过热)")
    if len(mar) and bool(mar["ice_cold"].iloc[-1]):
        flags.append("融资买入占比≤15%分位(冰点)")
    if len(etf) and bool(etf["extreme"].iloc[-1]):
        flags.append("ETF极端大额")
    if bool(last["warn_bear"]):
        flags.append("防御板块≥85%分位(高拥挤)")
    if c["spot_lag"]:
        flags.append("期指对冲判断用的是前一日现货数据")
    if c["is50"]:
        flags.append("不计f1/f6(成分重合)")
    return base + [last[f] for f in FACTORS] + [
        last["core_score"], last["avg_score"], f"{int(last['n_active'])}/{5 if c['is50'] else 7}",
        str(last["verdict"]), "；".join(flags) or "正常"]


def _index_detail(nm, info, c, ctx, notes):
    asof, cls = ctx["asof"], c["cls"]
    out = {"code": info["code"], "future": info["fut"]}
    ma = an.ma_status(cls, asof)
    out["moving_average"] = {
        "state": ma["state"], "ma5": ma["ma5"], "ma20": ma["ma20"], "ma60": ma["ma60"],
        "distance_to_ma20(%)": _pct(ma["dist20"]), "ma20_change_5d(%)": _pct(ma["slope20"]),
        "ma5_ma20_cross": ma["cross"], "share_of_last_20d_above_ma60(%)": _pct(ma["above60_20d"]),
        "reason": ma["why"]}
    recent = cls.dropna()
    out["close_last_20d"] = _table(["date", "close"], recent[recent.index <= asof].tail(20).items())
    if len(c["ov"]):
        h = c["ov"].tail(10)
        out["factor_history_10d"] = _table(
            ["date"] + FACTORS + ["composite", "verdict"],
            [[d] + [row[f] for f in FACTORS] + [row["avg_score"], row["verdict"]] for d, row in h.iterrows()])

    e = c["etf"]
    if e:
        total = sum(abs(x["etf"]["day"]) for x in ctx["per"].values() if x["etf"]) or np.nan
        out["etf_flow"] = {
            "data_date": e["date"], "etf_count": e["n_etf"],
            "net_subscription_亿": {"day": e["day"], "week": e["wtd"], "month": e["mtd"], "5d": e["d5"], "20d": e["d20"]},
            "vs_fund_size(%)": {"5d": _pct(e["norm_d5"]), "20d": _pct(e["norm_d20"]),
                                "week": _pct(e["norm_wtd"]), "month": _pct(e["norm_mtd"])},
            "turnover_vs_prior_20d_avg_multiple": e["amount_x"],
            "share_of_four_groups_today(%)": _pct(e["day"] / total),
            "daily_net_subscription_last_10d_亿": _table(["date", "亿"], c["etf_f"][c["etf_f"].index <= asof].tail(10).items())}
    else:
        notes.add(f"{nm} ETF资金")

    m = c["mg_sum"]
    if m:
        out["margin"] = {
            "data_date": m["date"], "balance_亿": m["bal"], "buy_亿": m["buy"],
            "balance_change_亿": {"day": m["dbal_day"], "week": m["dbal_wtd"], "month": m["dbal_mtd"]},
            "buy_to_turnover(%)": {"day": _pct(m.get("ratio")), "5d_avg": _pct(m.get("ratio5")),
                                   "20d_avg": _pct(m.get("ratio20"))},
            "percentile_120d(0-100)": _pct(m.get("pct")), "turnover_coverage(%)": _pct(m["coverage"])}
        g = c["mg"][c["mg"].index <= asof].tail(10)
        out["margin_last_10d"] = _table(["date", "buy_to_turnover(%)", "balance_亿"],
                                        [[d, _pct(r["ratio"]), r["bal"]] for d, r in g.iterrows()])
    else:
        notes.add(f"{nm} 融资融券")

    if c["tot"] is None:
        notes.add(f"{nm} 期指持仓")
    else:
        out["futures"] = notes.run(f"{nm} 期指明细", lambda: _futures(nm, info, c, ctx), {})

    def backtest():
        comp, fac = an.overview_backtest(cls, c["ov_bt"], horizons=(5, 10))
        return {"composite_signal": _frame(comp, ["占比", "后5日均涨跌", "后10日均涨跌", "后5日上涨占比", "方向命中率(5日)"]),
                "single_factors": _frame(fac, ["触发率(|1|)", "+1后5日均涨跌", "-1后5日均涨跌", "多空差(+1减-1)", "方向命中率(5日)"])}

    out["backtest_reliability"] = notes.run(f"{nm} 回测统计", backtest)
    return out


def _futures(nm, info, c, ctx):
    asof, tot, cls, v = ctx["asof"], c["tot"], c["cls"], info["fut"]
    last = tot.iloc[-1]
    chg = lambda col, n: last[col] - tot[col].iloc[-1 - n] if len(tot) > n else np.nan  # noqa
    out = {"top20_members_contracts_手": {
        "data_date": tot.index[-1], "long": last["long"], "short": last["short"], "net(long-short)": last["net"],
        "long_change_1d": chg("long", 1), "short_change_1d": chg("short", 1), "net_change_1d": chg("net", 1),
        "net_change_5d": chg("net", 5), "net_change_week": _since(tot["net"], "W"),
        "net_change_month": _since(tot["net"], "M")}}
    hf = c["hf"]
    if len(hf):
        h = hf.iloc[-1]
        out["short_position_nature"] = {
            "label": str(h["label"]), "data_date": hf.index[-1], "window_days": config.HEDGE["window"],
            "short_added_亿": h["short_add"], "long_added_亿": h["long_add"], "spot_added_亿": h.get("spot_add"),
            "spot_from_etf_亿": h.get("spot_etf"), "spot_from_margin_亿": h.get("spot_margin"),
            "short_to_spot_ratio": h.get("ratio"), "uses_previous_day_spot": c["spot_lag"]}
    stats = an.label_stats(an.hedge_frame(tot, cls, info["mult"], c["etf_f"], c["dbal"], config.HEDGE,
                                          True, len(c["mg"]) > 0), cls, 5)
    out["label_history_next_5d"] = _frame(stats, ["后5日均涨跌", "上涨占比", "按假设方向命中率"], index_name="标签")

    basis = c["basis"]
    if len(basis):
        b = basis[basis.index <= asof]
        if len(b):
            out["basis_main_contract"] = {
                "data_date": b.index[-1], "contract": b["contract"].iloc[-1], "basis_points": b["basis"].iloc[-1],
                "annualised(%)": _pct(b["ann"].iloc[-1]),
                "annualised_5d_ago(%)": _pct(b["ann"].iloc[-6]) if len(b) > 5 else None}
        if len(b) > 2:
            fdaily = ctx["fdaily"]
            oi = fdaily[(fdaily["variety"] == v) & (fdaily["date"] <= asof)].groupby("date")["oi"].sum().diff()
            doi = oi.reindex(b.index)
            ret = cls.pct_change().reindex(b.index)
            out["price_vs_open_interest"] = an.oi_price_quadrant(ret.iloc[-1], doi.iloc[-1])
            out["open_interest_change_1d_手"] = doi.iloc[-1]

    rank = ctx["rank"]
    day = rank.loc[(rank["variety"] == v) & (rank["date"] <= asof), "date"].max()
    members = an.member_table(rank, day, v)
    if len(members):
        keep = members.index.isin(config.WATCH_MEMBERS)
        keep[:3] = True                     # 净空最多的 3 家
        keep[-3:] = True                    # 净多最多的 3 家
        out["member_seats_手"] = _frame(members[keep], index_name="席位")
        out["member_seats_date"] = day
    return out


def _sectors(ctx):
    asof, close, bench = ctx["asof"], ctx["sec_close"], ctx["bench"]
    bench_r = an.period_returns(bench, asof)
    bench5, bench20 = _ret(bench, asof, 5), _ret(bench, asof, 20)
    rows, stocks = [], []
    for nm, info in config.SECTORS.items():
        codes = [c for c, _ in info["stocks"]]
        have = [c for c in codes if c in close.columns]
        if have:
            b = an.basket_returns(close, codes, asof)
            curve = an.basket_curve(close.loc[close.index <= asof, have].dropna(how="all"), have)
        else:
            b, curve = {"n": 0, "day": np.nan, "wtd": np.nan, "mtd": np.nan, "breadth": np.nan}, EMPTY
        r5, r20 = _ret(curve, asof, 5), _ret(curve, asof, 20)
        rows.append([nm, ROLE[info["role"]], f"{b['n']}/{len(codes)}",
                     _pct(b["day"]), _pct(b["wtd"]), _pct(b["mtd"]), _pct(r5), _pct(r20),
                     _pct(b["day"] - bench_r["day"]), _pct(b["wtd"] - bench_r["wtd"]),
                     _pct(b["mtd"] - bench_r["mtd"]), _pct(r5 - bench5), _pct(r20 - bench20), _pct(b["breadth"])])
        for code, name in info["stocks"]:
            if code not in close.columns:
                continue
            s = close[code].dropna()
            s = s[s.index <= asof]
            if not len(s):
                continue
            r = an.period_returns(s, asof)
            stocks.append([nm, code, name, s.index[-1], r["close"], _pct(r["day"]), _pct(r["wtd"]),
                           _pct(r["mtd"]), _pct(_ret(s, asof, 5)), _pct(_ret(s, asof, 20))])
    def_codes = ctx["def_codes"]
    d = an.basket_returns(close, def_codes, asof)
    out = {
        "definition": "防御篮子=角色为防御的板块成分股前复权等权；excess=相对沪深300",
        "benchmark_沪深300(%)": {"day": _pct(bench_r["day"]), "week": _pct(bench_r["wtd"]),
                                "month": _pct(bench_r["mtd"]), "5d": _pct(bench5), "20d": _pct(bench20)},
        "defensive_basket_excess(%)": {k: _pct(d[key] - bench_r[key]) for k, key in
                                       (("day", "day"), ("week", "wtd"), ("month", "mtd"))},
        "sectors": _table(["sector", "role", "stocks_with_data", "day(%)", "week(%)", "month(%)", "5d(%)",
                           "20d(%)", "excess_day(%)", "excess_week(%)", "excess_month(%)", "excess_5d(%)",
                           "excess_20d(%)", "share_up_today(%)"], rows),
        "stocks": _table(["sector", "code", "name", "last_date", "close_qfq", "day(%)", "week(%)",
                          "month(%)", "5d(%)", "20d(%)"], stocks)}
    style = ctx["sec_style"]
    if len(style):
        h = style.tail(10)
        out["defensive_style_last_10d"] = _table(
            ["date", "signal_f1", "excess_5d(%)", "excess_20d(%)", "relative_percentile_120d", "crowded"],
            [[d_, r["sig"], _pct(r["ex5"]), _pct(r["ex20"]), _pct(r["pct120"]), bool(r["crowded"])]
             for d_, r in h.iterrows()])
    refs = []
    for nm, code in config.REF_ETFS.items():
        if loaders.has_local(code):
            p = loaders.load_price(code, adjust="qfq")["close"]
            r = an.period_returns(p, asof)
            refs.append([nm, code, _pct(r["day"]), _pct(r["wtd"]), _pct(r["mtd"]),
                         _pct(_ret(p, asof, 5)), _pct(_ret(p, asof, 20))])
    out["reference_etfs"] = _table(["etf", "code", "day(%)", "week(%)", "month(%)", "5d(%)", "20d(%)"], refs)
    return out


def _cross_border(cb):
    panel = cb["panel"]
    last = panel.iloc[-1]
    vote = {1.0: "偏防御(背离延续)", -1.0: "偏宽基(背离收敛)", 0.0: "中性"}
    meta = []
    for _, m in cb["meta"].iterrows():
        change = m["MA20近5日变化"]
        meta.append([m["指标"], m["最新值"], m["MA5"], m["MA20"], _pct(change),
                     "bp" if m["is_rate"] else "%", vote.get(m["短期5日动向"], "无数据"),
                     vote.get(m["趋势投票"], "无数据"), m["时区对齐"]])
    return {
        "verdict": last["verdict"], "indicators_available": last["n_avail"],
        "votes_defensive": last["n_cont"], "votes_broad": last["n_conv"], "net_score(-1~1)": last["net_score"],
        "net_score_5d_avg": last["net_score_ma5"], "impulse_5d": last["imp_score"],
        "broad_convergence_streak_days": last["conv_streak"], "defensive_over_hs300_ratio": last["rel_ratio"],
        "defensive_over_hs300_percentile_120d": _pct(last["rel_pct120"]),
        "cn_minus_us_10y_yield_pct_points": last["spread_cn_us"],
        "indicators": _table(["indicator", "latest", "ma5", "ma20", "ma20_change_5d", "change_unit",
                              "impulse_5d", "trend_vote", "timing"], meta),
        "history_10d": _table(["date", "verdict", "net_score", "defensive_over_hs300", "cn_minus_us_10y"],
                              [[d, r["verdict"], r["net_score"], r["rel_ratio"], r["spread_cn_us"]]
                               for d, r in panel.tail(10).iterrows()]),
        "history_check": _frame(an.cross_border_validation(cb, horizons=(5, 10)),
                                ["占比", "后5日相对超额均值", "后10日相对超额均值", "后5日防御跑赢占比", "按方向命中率(5日)"])}


def _fx(fx_df, info):
    valid = fx_df.dropna(subset=["rate"])
    last, today = valid.iloc[-1], fx_df.iloc[-1]
    h = valid.tail(60)
    return {
        "meaning": "1 美元兑多少人民币；上行=人民币贬值", "source": info["source"],
        "last_observation": info["last_obs"], "stale_at_as_of": bool(pd.isna(today["rate"])),
        "usd_cny": last["rate"], "ma5": last["ma5"], "ma20": last["ma20"],
        "ma20_change_5d(%)": _pct(last["slope20"]), "change_5d(%)": _pct(last["chg5"]),
        "change_20d(%)": _pct(last["chg20"]), "signal_f7_at_as_of": today["sig"],
        "history_60d": _table(["date", "usd_cny", "signal_f7"], [[d, r["rate"], r["sig"]] for d, r in h.iterrows()])}


def _proxies(proxy, asof):
    rows = []
    for symbol, g in proxy.groupby("symbol"):
        s = pd.Series(pd.to_numeric(g["close"], errors="coerce").to_numpy(),
                      index=pd.DatetimeIndex(pd.to_datetime(g["date"]))).dropna().sort_index()
        s = s[s.index <= asof]
        if not len(s):
            continue
        is_rate = symbol in ("US10Y", "CN10Y")

        def change(n, s=s, is_rate=is_rate):
            if len(s) <= n:
                return None
            return (s.iloc[-1] - s.iloc[-1 - n]) * 100 if is_rate else _pct(s.iloc[-1] / s.iloc[-1 - n] - 1)

        rows.append([symbol, s.index[-1], s.iloc[-1], change(1), change(5), change(20), "bp" if is_rate else "%"])
    return {"note": "各市场自身交易日；美股、美债、离岸汇率的同日收盘晚于A股当日收盘",
            **_table(["symbol", "last_date", "close", "change_1d", "change_5d", "change_20d", "change_unit"], rows)}


def _market_average(def_codes, asof):
    frames = (("全A平均股价", an.market_avg_frame(fetchers.read_ds("market_avg"), asof)),
              ("防御篮子平均股价", an.basket_avg_frame(fetchers.read_ds("sector_px"), def_codes, asof)))
    rows = []
    for label, frame in frames:
        if frame is None or not len(frame):
            continue
        s = frame["adj_avg"].dropna()
        r = an.period_returns(s, asof)
        rows.append([label, s.index[-1], frame["n"].iloc[-1], s.iloc[-1], _pct(r["day"]),
                     _pct(_ret(s, asof, 5)), _pct(_ret(s, asof, 20)), _pct(_ret(s, asof, 60))])
    return _table(["basket", "last_date", "stocks", "adjusted_avg_price", "day(%)", "5d(%)", "20d(%)", "60d(%)"],
                  rows) if rows else None


WEIGHTED_GUIDE = [
    "A second, independent read of the same seven factors; it is NOT the +1/-1 table. Each factor combines (a) the percentile of its "
    "current level over the past 250 trading days (level_score, -1..+1) and (b) the percentile of its recent change "
    "(momentum_score, -1..+1). Factors carry different weights and are summed to a composite in -100..+100, then smoothed over 3 days.",
    "Horizons: 'short' = 5-10 trading days, 'mid' = 10-30 trading days. This differs from the 1-5d / 5-20d wording of the prompt: use "
    "'short' for your short-term view and 'mid' for your medium-term view, and say that the horizons differ.",
    "A verdict turns bullish/bearish only after 3 consecutive days beyond +25/-25 and is released when the composite falls back inside "
    "+/-10. A composite inside that band is neutral even if its sign is positive: do not call +8 bullish.",
    "weight_agreement(%) = share of 200 random alternative weight sets that give the same verdict. Below 70 the call depends on the "
    "weights: say it is fragile. data_coverage(%) below 70 means insufficient data.",
    "The weights are expert judgment, not fitted. A history check over 2024-07..2026-12 (about 590 trading days, run 2026-12-16) "
    "found: the composite's rank correlation with the following 5-30 day returns was weakly positive for CSI 300 / CSI 500 / "
    "CSI 1000 (about +0.06 to +0.18) and about zero or slightly negative for SSE 50, none of it statistically significant; it beat "
    "the old +1/-1 score but did not beat equal weights; and the verdict buckets did not separate outcomes (bearish verdicts on "
    "CSI 500 / CSI 1000 were often followed by rebounds, bullish ones were no better than average, over only a few episodes). "
    "So read a verdict as a description of the current state, not as a forecast. Treat this block as a second opinion, never more "
    "authoritative than the factor tables. When it disagrees with the +1/-1 composite, name the factors responsible "
    "(contribution_points = points of the composite before smoothing).",
    "Discount any factor named in cautions (ETF policy-fund event, crowding rule, short history). indicators shows the raw numbers "
    "behind each factor: if one looks implausible, say so instead of building on it.",
    "Securities lending (short-selling balance) is display-only and not part of the score.",
]


def _weighted_score(asof, per):
    """四大指数 × 两个周期的加权评分。和「🧮 加权评分」页签用同一套 score_inputs / score_tables，数字一致。"""
    import factor_score as fs
    import score_inputs as si
    import score_tables as stb

    D = si.build_data(asof=asof)
    res = si.score_all(D, asof=asof, lag_t1=False)
    if not res:
        raise ValueError("没有可评分的指数（缺少指数日线）")
    cfg = fs.settings()
    hz = list(cfg["horizons"])
    old = {nm: c["ov"] for nm, c in per.items() if c.get("ov") is not None and len(c["ov"])}
    order = {nm: i for i, nm in enumerate(config.INDEXES)}
    rows = []
    for h in hz:
        for _, r in stb.summary_with_notes(res, h, asof, old).iterrows():
            rows.append([r["指数"], h, r["日期"], r["综合分"], r["5日变化"], r["判断"], _pct(r["权重一致率"]), _pct(r["数据覆盖"]),
                         r.get("旧综合分(±1平均)"), r.get("旧判断"), r["提示"] or None])
    rows.sort(key=lambda x: (order.get(x[0], 99), hz.index(x[1])))
    detail = {}
    for nm, rs in res.items():
        per_h = {}
        for h in hz:
            lt = rs.latest(h, asof)
            if not lt:
                continue
            d = lt["date"]
            ft = stb.factor_table(rs, h, d)
            hist = rs.frame[h].loc[:d].tail(10)
            per_h[h] = {
                "factors": _table(
                    ["factor", "weight(%)", "percentile(0-100)", "level_score", "momentum_score", "factor_score",
                     "contribution_points", "indicators"],
                    [[r["因子"], _pct(r["权重"]), _pct(r["综合分位"]), r["水平分"], r["动量分"], r["因子分"], r["贡献(点)"], r["主要指标"]]
                     for _, r in ft.iterrows()]),
                "composite_last_10d": _table(
                    ["date", "composite", "verdict"],
                    [[i, x["composite"], fs.verdict_text(x["state"], x["run_up"], x["run_dn"], cfg["confirm_days"])]
                     for i, x in hist.iterrows()]),
                "cautions": stb.notes(rs, d, h) or None}
        detail[nm] = per_h
    return {
        "how_to_read": WEIGHTED_GUIDE,
        "horizons": {h: cfg["horizons"][h]["label"] for h in hz},
        "weights(%)": {h: {fs.NAMES[f]: _pct(w) for f, w in cfg["weights"][h].items()} for h in hz},
        "summary": _table(["index", "horizon", "date", "composite(-100..100)", "change_5d", "verdict", "weight_agreement(%)",
                           "data_coverage(%)", "old_pm1_average", "old_verdict", "cautions"], rows),
        "indices": detail}


# ───────────── 组装 ─────────────
def build(asof=None):
    """返回 (快照文本, 缺失项列表)。四大指数在同一份快照里。"""
    codes = [v["code"] for v in config.INDEXES.values()]
    idx_close = loaders.load_panel(codes, "close")
    bench_code = config.INDEXES[config.BENCH]["code"]
    if idx_close.empty or bench_code not in idx_close.columns:
        raise ValueError("缺少指数日线（至少需要沪深300），请先到「数据」页更新")
    dates = idx_close.dropna(how="all").index
    asof = dates[dates <= pd.Timestamp(asof)][-1] if asof is not None else dates[-1]
    idx_close = idx_close.reindex(columns=codes)
    notes = _Notes()
    for nm, info in config.INDEXES.items():
        if idx_close[info["code"]].dropna().empty:
            notes.add(f"{nm} 指数日线")

    # 公共数据
    ctx = {"asof": asof, "idx_close": idx_close, "bench": idx_close[bench_code]}
    sec_codes = sorted({c for s in config.SECTORS.values() for c, _ in s["stocks"]})
    etf_codes = sorted({c for v in config.ETF_GROUPS.values() for c in v})
    ctx["def_codes"] = def_codes = [c for s in config.SECTORS.values() if s["role"] == "defensive" for c, _ in s["stocks"]]
    ctx["sec_close"] = notes.run("板块个股日线", lambda: loaders.load_panel(sec_codes, adjust="qfq"), pd.DataFrame())
    sec = ctx["sec_close"]
    etf_close = notes.run("ETF日线", lambda: loaders.load_panel(etf_codes, "close", tail=500), pd.DataFrame())
    ctx["etf_amount"] = notes.run("ETF成交额", lambda: loaders.load_panel(etf_codes, "amount", tail=500), pd.DataFrame())
    shares = fetchers.read_ds("etf_shares")
    flow, aum = (notes.run("ETF份额", lambda: an.etf_flow_wide(shares, etf_close), (None, None))
                 if len(shares) else (None, None))
    ctx.update(flow=flow, aum=aum, margin=fetchers.read_ds("margin"), cons=fetchers.read_ds("index_cons"),
               rank=fetchers.read_ds("cffex_rank"), fdaily=fetchers.read_ds("cffex_daily"))
    proxy = fetchers.read_ds("proxy_daily")
    def_cols = [c for c in def_codes if c in sec.columns]
    curve = (an.basket_curve(sec.loc[sec.index <= asof, def_cols].dropna(how="all"), def_codes)
             if def_cols else EMPTY)
    ctx["cb"] = notes.run("跨境资金", lambda: an.cross_border_analysis(proxy, ctx["bench"], curve, asof), {}) \
        if len(proxy) else {}
    ctx["sec_style"] = notes.run("避险板块风格", lambda: an.sector_style_series(sec, def_codes, ctx["bench"], asof),
                                 pd.DataFrame()) if len(sec) else pd.DataFrame()
    bench_dates = ctx["bench"].dropna().index
    fx_df, fx_info = notes.run("汇率", lambda: an.fx_factor_frame(
        proxy, bench_dates[bench_dates <= asof], getattr(config, "FX_FACTOR", None)), (pd.DataFrame(), {}))
    ctx["fx"] = fx_df

    ctx["per"] = {nm: _index_context(nm, info, ctx, notes) for nm, info in config.INDEXES.items()}
    ws = notes.run("加权评分", lambda: _weighted_score(asof, ctx["per"]))

    snap = {
        "scope": "四大指数联合分析：" + "、".join(config.INDEXES),
        "as_of": asof,
        "units": "名称带 (%) 的数值是百分数(1.5 表示 1.5%)；亿 = 1亿元人民币；手 = 期指合约张数；分位为 0-100",
        "factor_legend": FACTOR_LEGEND,
        "score_rule": "+1 对指数偏多，-1 偏空，0 中性，null 无数据；上证50 与防御板块成分重合，不计 f1 和 f6；"
                      "composite = 可用因子的平均分",
        "overview": _table(["index", "close", "day(%)", "week(%)", "month(%)", "5d(%)", "20d(%)"] + FACTORS
                           + ["core_f2_to_f5", "composite", "factors_available", "verdict", "flags"],
                           [_overview_row(nm, c, asof) for nm, c in ctx["per"].items()]),
        **({"weighted_score": ws} if ws else {}),
        "indices": {nm: notes.run(f"{nm} 明细", lambda nm=nm, info=info: _index_detail(nm, info, ctx["per"][nm], ctx, notes))
                    for nm, info in config.INDEXES.items()},
    }
    if len(sec):
        snap["defensive_hedge_sectors"] = notes.run("避险板块与个股", lambda: _sectors(ctx))
    else:
        notes.add("避险板块与个股")
    if ctx["cb"]:
        snap["cross_border_and_rates"] = notes.run("跨境资金明细", lambda: _cross_border(ctx["cb"]))
    else:
        notes.add("跨境资金与利率")
    if len(fx_df) and fx_df["rate"].notna().any():
        snap["fx_usd_cny"] = notes.run("汇率明细", lambda: _fx(fx_df, fx_info))
    else:
        notes.add("汇率")
    if len(proxy):
        snap["global_proxies"] = notes.run("外资代理指数", lambda: _proxies(proxy, asof))
    snap["market_average_price"] = notes.run("平均股价", lambda: _market_average(def_codes, asof))
    if snap["market_average_price"] is None:
        notes.add("平均股价")
    fresh = notes.run("数据时效", freshness.collect)
    if fresh is not None:
        snap["data_freshness"] = _table(["data", "latest", "status"],
                                        [[r["数据"], r["最新日期"], r["状态"]] for _, r in fresh.iterrows()])
    stale = [f"{label}只到 {pd.Timestamp(df['date'].max()).date()}"
             for label, df in (("融资融券", ctx["margin"]), ("ETF份额", shares),
                               ("期指持仓排名", ctx["rank"]), ("期指日行情", ctx["fdaily"]))
             if len(df) and pd.Timestamp(df["date"].max()) < asof]
    snap["data_notes"] = {"older_than_as_of": stale, "missing": notes.missing}
    return _dumps(_clean(snap)), notes.missing
