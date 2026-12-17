"""加权评分的数据整理层：把页面 / 报告里已经算好的各类数据，整理成 factor_score 需要的"状态序列"。

约定
  * 每条状态序列的方向都已调成"越大越偏多"（例如美元兑人民币上行 = 人民币贬值 = 偏空，所以取负对数）。
  * 只用统计截止日 asof（含当天）之前的数据；纯 pandas，不联网、不依赖网页，便于单测。
  * 融券（rq_*）只展示、不进评分：2023 年起的融券限制让历史口径断裂，分位数会误导。

数据字典 D（页面用已有变量拼出来，命令行用 build_data() 从本地文件读出来）
    indexes   {指数名: {"code", "fut", "mult"}}      即 config.INDEXES
    bench     基准指数名（config.BENCH）
    idx_close 指数日线收盘宽表（列 = 指数代码）
    sec_close 避险板块成分股前复权收盘宽表；def_codes = 防御板块股票代码列表
    flow, aum ETF 净申购(亿元)、规模(亿元)宽表（an.etf_flow_wide 的返回）；etf_groups = config.ETF_GROUPS
    mg        {指数名: an.margin_group(...) 的结果}
    rank_tot  {指数名: an.rank_totals(...) 的结果}；basis = {指数名: an.basis_series(...) 的结果}
    cb_series an.cross_border_analysis(...)["series"]；fx_rate = an.fx_factor_frame(...) 的 "rate" 列
    old       {指数名: 旧版六因子面板}（可选，只用来并排展示旧分）
缺哪一块，对应因子就记为"无数据"，综合分按剩下的权重重新归一（有数据的权重 < 70% 时显示"数据不足"）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import analytics as an
import factor_score as fs
from factor_score import Component

STALE_RUN = 10          # ⑥ 的外盘序列被前向填充后，连续这么多个交易日数值完全不变 → 视为数据停更
BASIS_MIN_DAYS = 7      # ③ 年化基差：距交割不足这么多天的合约不算（年化会被放大）
BASIS_CLIP = 0.40       # ③ 年化基差截到 ±40%


# ───────────── 小工具 ─────────────
def _upto(x, asof):
    if x is None or asof is None:
        return x
    return x[x.index <= pd.Timestamp(asof)]


def _has(x) -> bool:
    return x is not None and len(x) > 0


def _ln(s: pd.Series) -> pd.Series:
    s = pd.Series(s).astype(float)
    return np.log(s.where(s > 0))


def _roll_sum(x: pd.Series, k: int, min_frac: float = 0.8) -> pd.Series:
    """k 日滚动求和。窗口里缺几天也行（至少 min_frac 的天数有数据），并按有数据的天数折算成 k 天。"""
    need = int(np.ceil(min_frac * k))
    total = x.rolling(k, min_periods=need).sum()
    n = x.rolling(k, min_periods=1).count()
    return total * k / n.where(n > 0)


def _drop_stale(s: pd.Series, max_run: int = STALE_RUN) -> pd.Series:
    """外盘序列被前向填充到 A 股日历后，停更会变成一长串完全相同的数。连续相同超过 max_run 个交易日的部分记为缺失。
    判断只用已发生的数据（第 max_run+1 个重复值才开始记缺失），不会改动过去。"""
    run = s.groupby(s.ne(s.shift()).cumsum()).cumcount()
    return s.where(run < max_run)


def _expiry(contract) -> pd.Timestamp:
    try:
        return pd.Timestamp(an.contract_expiry(str(contract)))
    except Exception:  # noqa
        return pd.NaT


def is_sse50(nm: str, info: dict) -> bool:
    return info.get("code") == "000016" or nm == "上证50"


def calendar(D: dict, nm: str, asof=None) -> pd.DatetimeIndex:
    """该指数的交易日历（有收盘价的日子，截止 asof）。"""
    col = D["indexes"][nm]["code"]
    ic = D.get("idx_close")
    if ic is None or col not in ic.columns:
        return pd.DatetimeIndex([])
    return _upto(ic[col].dropna().sort_index(), asof).index


# ───────────── 七个因子的状态序列 ─────────────
def f1_components(D: dict, asof=None) -> list:
    """① 避险板块：防御篮子 ÷ 沪深300 的相对强弱。防御跑赢 = 偏空，所以取负对数；极低值（防御过度拥挤）时水平分回升。
    所有指数共用同一个基准（沪深300），与旧版一致。"""
    sc, ic = D.get("sec_close"), D.get("idx_close")
    codes = D.get("def_codes") or []
    bcode = D["indexes"][D["bench"]]["code"]
    if not _has(sc) or not _has(ic) or bcode not in ic.columns or not codes:
        return []
    b = _upto(ic[bcode].dropna().sort_index(), asof)
    cols = [c for c in codes if c in sc.columns]
    if b.empty or not cols:
        return []
    px = sc[sc.index <= b.index[-1]][cols].dropna(how="all")
    if px.empty:
        return []
    dc = an.basket_curve(px, cols)
    common = b.index.intersection(dc.index)
    if len(common) < 25:
        return []
    rel = (dc.loc[common] / dc.loc[common].iloc[0]) / (b.loc[common] / b.loc[common].iloc[0])
    return [Component("防御篮子÷沪深300（取反）", -np.log(rel), 1.0, crowd="lower", show=rel, fmt="{:.3f}")]


def f2_components(D: dict, nm: str, asof=None, cfg: dict = None):
    """② ETF 资金：5 日、20 日净申购 ÷ 期初规模，各占一半。返回 (状态序列列表, 政策资金事件标记)。
    5 日净申购/规模绝对值 ≥ cfg["etf_extreme"]（默认 3%）视为护盘 / 清仓等极端事件，不当作普通资金信号。
    同一笔资金会留在 20 日净申购里近 20 天，所以标记从最后一次极端读数起再延续 cfg["etf_extreme_hold"]（默认 20）个交易日，
    否则 5 日读数一平静，② 就会把还装在 20 日里的那笔事件资金当成普通的大幅流入。"""
    cfg = fs.settings(cfg)
    flow, aum = D.get("flow"), D.get("aum")
    cols = [c for c in D.get("etf_groups", {}).get(nm, []) if _has(flow) and c in flow.columns and _has(aum) and c in aum.columns]
    if not cols:
        return [], None
    f = _upto(flow[cols].sum(axis=1, min_count=1).sort_index(), asof)
    a = _upto(aum[cols].sum(axis=1, min_count=1).sort_index(), asof)
    if f.dropna().empty:
        return [], None
    a_al = a.reindex(a.index.union(f.index)).sort_index().ffill().reindex(f.index)
    comps, n5 = [], None
    for k in (5, 20):
        base = a_al.shift(k)
        norm = _roll_sum(f, k) / base.where(base > 0)
        comps.append(Component(f"{k}日净申购/规模", norm, 0.5, show=norm, fmt="{:+.2%}"))
        if k == 5:
            n5 = norm
    ext = (n5.abs() >= cfg["etf_extreme"]).where(n5.notna(), False)
    hold = int(cfg.get("etf_extreme_hold", 20))
    if hold > 1:
        ext = ext.astype(int).rolling(hold, min_periods=1).max().astype(bool)
    return comps, ext


def f3_components(D: dict, nm: str, asof=None) -> list:
    """③ 期指持仓：前 20 席净持仓失衡度 (多-空)/(多+空)、主力合约年化基差，各占一半。
    净多增加、贴水收窄 = 偏多。"空单性质"（偏对冲 / 偏投机）是一套启发式阈值，没有放进评分。"""
    comps = []
    tot = D.get("rank_tot", {}).get(nm)
    if _has(tot):
        t = _upto(tot.sort_index(), asof)
        den = (t["long"] + t["short"]).where(lambda x: x > 0)
        imb = (t["long"] - t["short"]) / den
        comps.append(Component("前20席净持仓失衡度", imb, 0.5, show=imb, fmt="{:+.1%}"))
    bs = D.get("basis", {}).get(nm)
    if _has(bs) and {"F", "S", "contract"} <= set(bs.columns):
        b = _upto(bs.sort_index(), asof)
        days = (pd.DatetimeIndex([_expiry(c) for c in b["contract"]]) - b.index).days
        days = pd.Series(np.asarray(days, float), index=b.index)
        ann = (b["F"] / b["S"] - 1.0) * 365.0 / days.where(days >= BASIS_MIN_DAYS)
        if "scale_bad" in b.columns:
            ann = ann.where(~b["scale_bad"].astype(bool))
        ann = ann.replace([np.inf, -np.inf], np.nan).clip(-BASIS_CLIP, BASIS_CLIP).ffill(limit=3)
        comps.append(Component("主力合约年化基差", ann, 0.5, show=ann, fmt="{:+.1%}"))
    return comps


def f4_components(D: dict, nm: str, asof=None) -> list:
    """④ 融资融券：融资买入占比（拥挤度规则：极高时反而降低分数）、ln 融资余额，各占一半。融券只展示、不评分。"""
    g = D.get("mg", {}).get(nm)
    if not _has(g):
        return []
    g = _upto(g.sort_index(), asof)
    comps = []
    if "ratio" in g.columns:
        comps.append(Component("融资买入占比", g["ratio"], 0.5, crowd="upper", show=g["ratio"], fmt="{:.2%}"))
    if "bal" in g.columns:
        comps.append(Component("融资余额", _ln(g["bal"]), 0.5, show=g["bal"], fmt="{:,.0f} 亿"))
    return comps


def f5_components(D: dict, nm: str, asof=None) -> list:
    """⑤ 均线：收盘相对 MA20、MA20 相对 MA60、MA20 的 5 日斜率（都取对数比），各占 1/3。"""
    col = D["indexes"][nm]["code"]
    ic = D.get("idx_close")
    if not _has(ic) or col not in ic.columns:
        return []
    px = _upto(ic[col].dropna().sort_index(), asof)
    if len(px) < 25:
        return []
    ma20, ma60 = px.rolling(20).mean(), px.rolling(60).mean()
    c1, c2, c3 = np.log(px / ma20), np.log(ma20 / ma60), np.log(ma20 / ma20.shift(5))
    return [Component("收盘相对MA20", c1, 1.0, show=np.expm1(c1), fmt="{:+.2%}"),
            Component("MA20相对MA60", c2, 1.0, show=np.expm1(c2), fmt="{:+.2%}"),
            Component("MA20近5日斜率", c3, 1.0, show=np.expm1(c3), fmt="{:+.2%}")]


# ⑥ 的四项：(列名, 方向, 取对数?, 名称, 显示格式)。方向 = 该指标上升对宽基股市偏多(+1)还是偏空(-1)，沿用旧版 def_sign 取反。
# 汇率那一项不放这里：它已经单独是 ⑦，放进来会把汇率算两遍。
F6_SPEC = (("kweb_a50", +1, True, "KWEB÷A50（离岸成长风险偏好）", "{:.3f}"),
           ("hsahp", -1, True, "AH溢价指数 HSAHP", "{:.2f}"),
           ("us10y", -1, False, "美债10Y收益率(%)", "{:.3f}"),
           ("cn10y", +1, False, "中债10Y收益率(%)", "{:.3f}"))


def f6_components(D: dict, asof=None) -> list:
    cb = D.get("cb_series")
    if not _has(cb):
        return []
    cb = _upto(cb.sort_index(), asof)
    comps = []
    for key, sign, use_ln, label, fmt in F6_SPEC:
        if key not in cb.columns:
            continue
        raw = _drop_stale(cb[key].astype(float))
        if raw.notna().sum() < 30:
            continue
        s = sign * (_ln(raw) if use_ln else raw)
        comps.append(Component(label, s, 0.25, show=raw, fmt=fmt))
    return comps


def f7_components(D: dict, asof=None) -> list:
    """⑦ 汇率：美元兑人民币上行 = 人民币贬值 = 偏空，取负对数。"""
    r = D.get("fx_rate")
    if not _has(r):
        return []
    r = _upto(r.sort_index(), asof)
    if r.notna().sum() < 30:
        return []
    return [Component("美元兑人民币（取反）", -_ln(r), 1.0, show=r, fmt="{:.4f}")]


# ───────────── 指数评分 ─────────────
def index_inputs(D: dict, nm: str, asof=None, cfg: dict = None):
    """一个指数的七个因子输入。返回 (inputs, etf_extreme)。上证50 不给 ①⑥（评分时也会跳过）。"""
    info = D["indexes"][nm]
    inputs = {"f3": f3_components(D, nm, asof), "f4": f4_components(D, nm, asof),
              "f5": f5_components(D, nm, asof), "f7": f7_components(D, asof)}
    inputs["f2"], ext = f2_components(D, nm, asof, cfg)
    if not is_sse50(nm, info):
        inputs["f1"] = f1_components(D, asof)
        inputs["f6"] = f6_components(D, asof)
    return inputs, ext


def score_all(D: dict, asof=None, lag_t1: bool = False, cfg: dict = None, names=None) -> dict:
    """所有指数的评分 {指数名: IndexScore}。没有日线的指数不输出。lag_t1=True：严格历史检验（ETF / 融资滞后一天）。"""
    out = {}
    for nm in (names or list(D["indexes"])):
        cal = calendar(D, nm, asof)
        if len(cal) < 30:
            continue
        inputs, ext = index_inputs(D, nm, asof, cfg)
        skip = fs.SSE50_SKIP if is_sse50(nm, D["indexes"][nm]) else ()
        out[nm] = fs.score_index(inputs, cal, cfg, lag_t1=lag_t1, skip=skip, etf_extreme=ext)
    return out


def equal_weight_cfg(cfg: dict = None) -> dict:
    """七个因子等权的配置（对照用）：其余设置不变。"""
    base = fs.settings(cfg)
    w = {h: {f: 1.0 / len(fs.FACTORS) for f in fs.FACTORS} for h in base["horizons"]}
    return dict(base, weights=w)


# ───────────── 汇总（页面和报告共用）─────────────
def summary_table(results: dict, h: str, asof=None, old: dict = None, with_agreement: bool = True) -> pd.DataFrame:
    """每个指数一行：综合分、5 日变化、判断、权重一致率、数据覆盖，以及旧版（±1 平均）并排。"""
    rows = []
    for nm, res in results.items():
        lt = res.latest(h, asof)
        if not lt:
            continue
        ag = np.nan
        if with_agreement:
            s = res.agreement(h, n_days=1)
            s = s[s.index <= lt["date"]]
            ag = s.iloc[-1] if len(s) else np.nan
        row = {"指数": nm, "日期": lt["date"].date(), "综合分": lt["composite"], "5日变化": lt["change5"],
               "判断": fs.verdict_text(lt["state"], lt["run_up"], lt["run_dn"], res.cfg["confirm_days"]),
               "权重一致率": ag, "数据覆盖": lt["avail"],
               "适用因子": f"{len(res.applicable)} 个"}
        o = (old or {}).get(nm)
        if _has(o) and "avg_score" in o.columns:
            o = o[o.index <= lt["date"]]
            if len(o):
                row["旧综合分(±1平均)"] = o["avg_score"].iloc[-1]
                row["旧判断"] = o["verdict"].iloc[-1]
        rows.append(row)
    return pd.DataFrame(rows)


# ───────────── 命令行用：从本地文件读出全部数据 ─────────────
def _empty_series() -> pd.Series:
    return pd.Series(dtype=float, index=pd.DatetimeIndex([]))


def build_data(read_ds=None, load_panel=None, asof=None, progress=None) -> dict:
    """从本地缓存和日线文件读出评分需要的全部数据（score_report.py 用；页面里已经有这些变量，不走这里）。
    推导逻辑和 views/dashboard.py 的预计算一致；区别是 ETF 日线、成分股成交额不再只取最近 500 天，深度回补的历史才用得上。"""
    import config
    import fetchers
    import loaders
    read_ds = read_ds or fetchers.read_ds
    load_panel = load_panel or loaders.load_panel
    say = progress or (lambda msg: None)

    idx_map = config.INDEXES
    idx_codes = [v["code"] for v in idx_map.values()]
    say("读取指数日线")
    idx_close = load_panel(idx_codes, "close", tail=None)
    bcode = idx_map[config.BENCH]["code"]
    if idx_close.empty or bcode not in idx_close.columns:
        raise ValueError(f"没有读到基准指数 {config.BENCH}（{bcode}）的日线。当前日线目录：{config.DAILY_DIR}。"
                         "请先在网页「数据」页下载，或检查 config.py 里的 ASHARE_DAILY_DIR。")
    idx_close = idx_close.reindex(columns=idx_codes)
    bench_close = idx_close[bcode]

    say("读取避险板块成分股（前复权）")
    sec_codes = sorted({c for s in config.SECTORS.values() for c, _ in s["stocks"]})
    def_codes = [c for s in config.SECTORS.values() if s["role"] == "defensive" for c, _ in s["stocks"]]
    sec_close = load_panel(sec_codes, "close", tail=None, adjust="qfq")

    say("计算 ETF 净申购")
    etf_all = sorted({c for v in config.ETF_GROUPS.values() for c in v})
    shares = read_ds("etf_shares")
    flow = aum = None
    if len(shares):
        flow, aum = an.etf_flow_wide(shares, load_panel(etf_all, "close", tail=None))

    say("计算融资融券（逐个指数读成分股成交额，较慢）")
    margin, cons = read_ds("margin"), read_ds("index_cons")
    mg = {}
    if len(margin) and len(cons):
        for nm, info in idx_map.items():
            cc = cons.loc[cons["index_code"] == info["code"], "code"].tolist()
            if cc:
                mg[nm] = an.margin_group(margin, cc, load_panel(cc, "amount", tail=None))

    say("计算期指持仓与基差")
    rank, fdaily = read_ds("cffex_rank"), read_ds("cffex_daily")
    rank_tot, basis = {}, {}
    for nm, info in idx_map.items():
        if len(rank):
            tot = an.rank_totals(rank, info["fut"])
            if len(tot):
                rank_tot[nm] = tot
        if len(fdaily):
            bs = an.basis_series(fdaily, idx_close[info["code"]], info["fut"])
            if len(bs):
                basis[nm] = bs

    say("计算跨境资金与汇率")
    proxy_df = read_ds("proxy_daily")
    cut = bench_close[bench_close.index <= pd.Timestamp(asof)] if asof is not None else bench_close
    def_df = sec_close[sec_close.index <= cut.index[-1]][[c for c in def_codes if c in sec_close.columns]].dropna(how="all") if len(sec_close) else pd.DataFrame()
    def_curve = an.basket_curve(def_df, def_codes) if len(def_df) else pd.Series(dtype=float)
    cb_res = an.cross_border_analysis(proxy_df, bench_close, def_curve, asof) if len(proxy_df) else {}
    fx_df, _ = an.fx_factor_frame(proxy_df, cut.dropna().index, getattr(config, "FX_FACTOR", None))

    return dict(indexes=idx_map, bench=config.BENCH, idx_close=idx_close, sec_close=sec_close, def_codes=def_codes,
                flow=flow, aum=aum, etf_groups=config.ETF_GROUPS, mg=mg, rank_tot=rank_tot, basis=basis, fdaily=fdaily,
                cb_res=cb_res, cb_series=(cb_res.get("series") if cb_res else None),
                fx_df=fx_df, fx_rate=(fx_df["rate"] if len(fx_df) else None))


def old_composites(D: dict, asof=None, lag_t1: bool = True) -> dict:
    """旧版六因子（±1 平均）面板 {指数名: DataFrame}，与 views/dashboard.py 的 ov_live / ov_bt 同口径，用来并排对照。
    需要 build_data() 产出的 D（含 fdaily、cb_res、fx_df）。"""
    import config
    ic, groups = D["idx_close"], D.get("etf_groups", {})
    bench = ic[D["indexes"][D["bench"]]["code"]]
    sc = D.get("sec_close")
    sec_style = an.sector_style_series(sc, D.get("def_codes") or [], bench, asof) if _has(sc) else pd.DataFrame()
    flow, aum = D.get("flow"), D.get("aum")
    fdaily = D.get("fdaily")
    out = {}
    for nm, info in D["indexes"].items():
        cls = ic[info["code"]]
        if cls.dropna().empty:
            continue
        etf_s = an.etf_group_norm_series(flow, aum, groups.get(nm, []), asof) if _has(flow) else pd.DataFrame()
        etf_f = an.etf_factor_series(etf_s)
        g = D.get("mg", {}).get(nm)
        mar_f = an.margin_factor_series(g, asof) if _has(g) else pd.DataFrame()
        fut_s = pd.Series(dtype=float)
        tot = D.get("rank_tot", {}).get(nm)
        if _has(tot):
            ef = an.etf_group_flow_series(flow, groups.get(nm, [])) if _has(flow) else _empty_series()
            dbal = g["dbal"] if _has(g) else _empty_series()
            hf, _ = an.aligned_hedge_frame(_upto(tot, asof), cls, info["mult"], ef, dbal, config.HEDGE, asof)
            fd_var = fdaily[fdaily["variety"] == info["fut"]] if _has(fdaily) else pd.DataFrame()
            fut_s = an.futures_factor_series(hf, D.get("basis", {}).get(nm, pd.DataFrame()), fd_var, cls, asof)
        out[nm] = an.overview_index_history(cls, sec_style, etf_f, fut_s, mar_f, D.get("cb_res") or {}, is_sse50=is_sse50(nm, info),
                                            asof=asof, lag_t1=lag_t1, fx_df=D.get("fx_df"))
    return out
