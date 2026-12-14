"""指数分析页的「🧮 加权评分」页签：只管显示；计算在 factor_score.py / score_inputs.py。

读法：综合分（-100~+100）= 各因子分按权重加权；每个因子分 = 水平分（当前值在过去 250 日里的百分位）和动量分（近期变化的百分位）的组合。
偏多 / 偏空要连续 3 天超过 ±25 才确认，所以单日冲高不会直接变成结论。红 = 偏多，绿 = 偏空（A 股习惯）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import factor_score as fs
import score_inputs as si

UP, DOWN, GREY = "#d62728", "#2ca02c", "#888888"      # 红涨绿跌
WIN = {"近120日": 120, "近1年(250日)": 250, "近3年(750日)": 750, "全部": 0}


@st.cache_data(show_spinner="计算加权评分…")
def _compute(_D, stamp_key, asof_str):
    """_D 前面的下划线 = 不参与缓存键（数据太大）；数据更新（stamp_key）或换了截止日就重算。"""
    return si.score_all(_D, asof=pd.Timestamp(asof_str), lag_t1=False)


def _col(v) -> str:
    if v is None or v != v:
        return ""
    return f"color:{UP}" if v > 0 else (f"color:{DOWN}" if v < 0 else "")


def _verdict_col(v) -> str:
    s = str(v)
    return f"color:{UP};font-weight:600" if s.startswith("偏多") else (f"color:{DOWN};font-weight:600" if s.startswith("偏空") else "")


def _last_at(s: pd.Series, d, max_back: int = 7):
    """某序列在 d 当天或之前最近一个有效值：(值, 日期)。离 d 超过 max_back 个自然日视为没有。"""
    if s is None or not len(s):
        return np.nan, None
    s = s[s.index <= d].dropna()
    if s.empty or (d - s.index[-1]).days > max_back:
        return np.nan, None
    return s.iloc[-1], s.index[-1]


def _fmt(fmt: str, v) -> str:
    return "—" if v is None or v != v else fmt.format(v)


def _notes(res: fs.IndexScore, d, h: str) -> list:
    out = []
    fl = res.flags.loc[d] if d in res.flags.index else None
    if fl is not None:
        if fl["etf_extreme"]:
            out.append("② ETF 极端申赎（疑似护盘/清仓），② 记 0")
        if fl["f1_crowd"]:
            out.append("① 防御拥挤（相对强弱分位 ≤20%），水平分回升")
        if fl["f4_crowd"]:
            out.append("④ 融资拥挤（买入占比分位 ≥80%），水平分回落")
    hs = fs.history_summary(res, h)
    short = [r["因子"] for _, r in hs.iterrows() if r["短历史"]]
    if short:
        out.append(f"短历史（窗口内观测不足 {res.cfg['window']} 天）：{'、'.join(short)}")
    return out


def _summary(results: dict, h: str, asof, old) -> pd.DataFrame:
    t = si.summary_table(results, h, asof, old=old)
    if t.empty:
        return t
    notes = []
    for _, r in t.iterrows():
        res, n = results[r["指数"]], []
        if r["数据覆盖"] == r["数据覆盖"] and r["数据覆盖"] < res.cfg["min_weight_share"]:
            n.append("数据不足")
        if r["权重一致率"] == r["权重一致率"] and r["权重一致率"] < 0.7:
            n.append("结论依赖权重")
        n += [x.split("（")[0] for x in _notes(res, pd.Timestamp(r["日期"]), h)]
        notes.append("；".join(n))
    t["提示"] = notes
    return t


def _show_summary(t: pd.DataFrame):
    cols = [c for c in ("指数", "日期", "综合分", "5日变化", "判断", "权重一致率", "数据覆盖", "旧综合分(±1平均)", "旧判断", "提示") if c in t.columns]
    d = t[cols].copy()
    sty = d.style.format({"综合分": "{:+.1f}", "5日变化": "{:+.1f}", "权重一致率": "{:.0%}", "数据覆盖": "{:.0%}", "旧综合分(±1平均)": "{:+.2f}"}, na_rep="—")
    for c in ("综合分", "5日变化", "旧综合分(±1平均)"):
        if c in d.columns:
            sty = sty.apply(lambda col: [_col(v) for v in col], subset=[c])
    sty = sty.apply(lambda col: [_verdict_col(v) for v in col], subset=["判断"])
    st.dataframe(sty, hide_index=True, width="stretch",
                 column_config={"提示": st.column_config.TextColumn("提示", width="large")} if "提示" in d.columns else None)


def _factor_table(res: fs.IndexScore, h: str, d) -> pd.DataFrame:
    rows = []
    for f in res.applicable:
        parts = res.parts.get(f, [])
        vals = []
        for p in parts:
            v, vd = _last_at(p["show"], d)
            vals.append(f"{p['name']} {_fmt(p['fmt'], v)}")
        pcts = [(p["w"], _last_at(p["p"], d)[0]) for p in parts]
        pcts = [(w, x) for w, x in pcts if x == x]
        pc = sum(w * x for w, x in pcts) / sum(w for w, _ in pcts) if pcts else np.nan
        rows.append({"因子": fs.NAMES[f], "权重": res.weights[h][f], "主要指标": "｜".join(vals) if vals else "无数据", "综合分位": pc,
                     "水平分": res.level.at[d, f], "动量分": res.mom[h].at[d, f], "因子分": res.scores[h].at[d, f],
                     "贡献(点)": res.contrib[h].at[d, f]})
    return pd.DataFrame(rows)


def _component_table(res: fs.IndexScore, h: str, d) -> pd.DataFrame:
    rows = []
    for f in res.applicable:
        for p in res.parts.get(f, []):
            v, vd = _last_at(p["show"], d)
            rows.append({"因子": fs.NAMES[f], "指标": p["name"], "最新值": _fmt(p["fmt"], v), "数据日": vd.date() if vd is not None else None,
                         "分位": _last_at(p["p"], d)[0], "水平分": _last_at(p["lvl"], d)[0], "动量分": _last_at(p["mom"][h], d)[0],
                         "拥挤规则": {"upper": "高端拥挤", "lower": "低端拥挤"}.get(p["crowd"], "")})
    return pd.DataFrame(rows)


def _contrib_chart(res: fs.IndexScore, h: str, d):
    c = res.contrib[h].loc[d].dropna()
    if c.empty:
        return None
    names = [fs.NAMES[f] for f in c.index]
    fig = go.Figure(go.Bar(x=c.to_numpy(), y=names, orientation="h", marker_color=[UP if v > 0 else DOWN for v in c],
                           text=[f"{v:+.1f}" for v in c], textposition="outside"))
    fig.update_layout(height=60 + 34 * len(c), margin=dict(t=30, b=10, l=10, r=30), yaxis=dict(autorange="reversed"),
                      title=f"各因子对综合分的贡献（合计 {c.sum():+.1f} 点，平滑前）", xaxis_title="点（-100~+100 的刻度）")
    return fig


def _history_chart(res: fs.IndexScore, h: str, d, n: int, px: pd.Series):
    f = res.frame[h]
    sub = f[f.index <= d]
    sub = sub.tail(n) if n else sub
    sub = sub[sub["composite"].notna()]
    if len(sub) < 2:
        return None
    cfg = res.cfg
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    # 偏多 / 偏空 的时间段做背景色
    run = (sub["state"] != sub["state"].shift()).cumsum()
    for _, g in sub.groupby(run):
        if g["state"].iloc[0] in (1.0, -1.0):
            fig.add_vrect(x0=g.index[0], x1=g.index[-1], fillcolor=UP if g["state"].iloc[0] > 0 else DOWN, opacity=0.10, line_width=0)
    fig.add_trace(go.Scatter(x=sub.index, y=sub["composite"], name="综合分（3日指数平滑）", line=dict(color="#1f77b4", width=2.2)), secondary_y=False)
    if px is not None and len(px):
        p = px[(px.index >= sub.index[0]) & (px.index <= d)]
        fig.add_trace(go.Scatter(x=p.index, y=p, name="指数收盘（右轴）", line=dict(color=GREY, width=1)), secondary_y=True)
    for y, dash in ((cfg["enter"], "dash"), (-cfg["enter"], "dash"), (cfg["exit"], "dot"), (-cfg["exit"], "dot"), (0, "solid")):
        fig.add_hline(y=y, line_dash=dash, line_color="#bbb", line_width=1)
    fig.update_yaxes(title_text="综合分", range=[-100, 100], secondary_y=False)
    fig.update_yaxes(title_text="指数", showgrid=False, secondary_y=True)
    fig.update_layout(height=400, margin=dict(t=80, b=10), hovermode="x unified",             # 上边距留够：标题在上、图例在标题下面，不重叠
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0),
                      title=f"综合分走势（±{cfg['enter']} 连续 {cfg['confirm_days']} 天确认，±{cfg['exit']} 内解除；红底 = 偏多期，绿底 = 偏空期）")
    return fig


def _agreement_chart(res: fs.IndexScore, h: str, d, n: int):
    ag = res.agreement(h, n_days=min(n or 500, 500))
    ag = ag[ag.index <= d].dropna()
    if len(ag) < 2:
        return None
    fig = go.Figure(go.Scatter(x=ag.index, y=ag, line=dict(color="#7f7f7f", width=1.6), name="权重一致率"))
    fig.add_hline(y=0.7, line_dash="dot", line_color="#bbb")
    fig.update_layout(height=200, margin=dict(t=30, b=10), yaxis=dict(range=[0, 1.02], tickformat=".0%"),
                      title="权重敏感度：随机换 200 组权重，结论与默认权重一致的比例（低于 70% 说明那几天的结论很依赖权重）")
    return fig


def _old_vs_new(res: fs.IndexScore, h: str, d, old_df, days: int = 10) -> pd.DataFrame:
    f = res.frame[h]
    f = f[f.index <= d].tail(days)
    rows = []
    for dt_, r in f.iterrows():
        row = {"日期": dt_.date(), "新综合分": r["composite"], "新判断": fs.verdict_text(r["state"], r["run_up"], r["run_dn"], res.cfg["confirm_days"])}
        if old_df is not None and len(old_df) and dt_ in old_df.index:
            row["旧综合分(±1平均)"] = old_df.at[dt_, "avg_score"]
            row["旧判断"] = old_df.at[dt_, "verdict"]
        rows.append(row)
    return pd.DataFrame(rows).iloc[::-1]


def _method(cfg: dict):
    w = cfg["weights"]
    lines = ["**怎么算**",
             f"1. 每个因子由 1~4 个指标组成，方向都调成「越大越偏多」（例如美元兑人民币上行 = 人民币贬值 = 偏空）；指标先做 {cfg['smooth']} 日平均。",
             f"2. **水平分**：指标现值在过去 {cfg['window']} 个交易日里的百分位 → 映射到 -1~+1。①④ 有拥挤度规则：百分位超过 {cfg['crowd_start']:.0%} 后，"
             f"水平分不再继续涨，而是从 +0.6 滑到 {cfg['crowd_floor']:+.1f}（融资买入占比创新高 ≠ 最偏多；防御篮子跑赢到极致 ≠ 最偏空，镜像处理）。",
             "3. **动量分**：指标近期变化（短期用 5、10 日，中期用 10、30 日，权重 6:4）在过去一年里的百分位 → -1~+1。",
             "4. **因子分** = 水平占比 × 水平分 + (1 − 水平占比) × 动量分；各因子再按自己过去一年的波动幅度做均衡，让名义权重等于实际影响。",
             f"5. **综合分** = Σ 权重 × 因子分 × 100，再做 {cfg['ema_span']} 日指数平滑；有数据的权重不到 {cfg['min_weight_share']:.0%} 时显示「数据不足」。上证50 不计 ①⑥（与防御板块 / 跨境成分重合），其余权重重新归一。",
             f"6. **结论**：连续 {cfg['confirm_days']} 天超过 +{cfg['enter']} 才确认偏多，回落到 +{cfg['exit']} 以下才解除（偏空对称）；② 的 5 日净申购 / 规模绝对值 ≥ {cfg['etf_extreme']:.0%} 视为护盘 / 清仓事件，② 当日记 0。",
             "7. **权重一致率**：随机换 200 组权重（每个 5%~30%），结论与默认权重一致的比例。", "",
             "**权重（判断，不是拟合结果）**", "",
             "| 因子 | " + " | ".join(cfg["horizons"][h]["label"] for h in cfg["horizons"]) + " | 水平占比 |", "|---|" + "---|" * (len(cfg["horizons"]) + 1)]
    for f in fs.FACTORS:
        lines.append(f"| {fs.NAMES[f]} | " + " | ".join(f"{w[h][f]:.0%}" for h in cfg["horizons"]) + f" | {cfg['level_share'][f]:.0%} |")
    lines += ["",
              "**限制**",
              "- 权重是判断：历史样本太短，回测定不出各因子的最优权重（5 日 IC 的误差约 ±0.07，30 日约 ±0.17）。命令行 `python score_report.py` 会做更保守的检验（只用来否决，不用来拟合）。",
              "- ④ 的融券余额只展示、不评分：2023 年起的融券限制让历史口径断裂，分位数会误导。③ 里「空单性质」（偏对冲 / 偏投机）是启发式阈值，没有放进评分。",
              "- 此页为实盘口径（ETF 份额、融资融券晚一天披露时沿用前一天的值）；严格历史检验里它们会滞后 1 个交易日。",
              "- 窗口内有效观测不足 250 天的因子标「短历史」，其百分位参考价值有限（在「数据」页做深度回补）。"]
    st.markdown("\n".join(lines))


def render(D: dict, stamp_key, asof, old: dict = None):
    """D：score_inputs 说明的数据字典（views/dashboard.py 用已有变量拼）；old：旧版六因子面板 {指数: DataFrame}，用来并排展示。"""
    cfg = fs.settings()
    asof = pd.Timestamp(asof)
    st.subheader("加权评分：百分位 + 近期变化，不是 ±1 记分")
    st.caption(f"统计截止：{asof.date()}　｜　红 = 偏多、绿 = 偏空　｜　综合分 -100~+100，连续 {cfg['confirm_days']} 天超过 ±{cfg['enter']} 才确认　｜　"
               "权重是判断，不是拟合结果，建议先和旧评分并排观察一段时间。")
    results = _compute(D, stamp_key, str(asof.date()))
    if not results:
        st.info("没有可评分的指数：指数日线不足 30 个交易日。请先到「数据」页下载日线。")
        return
    hz = list(cfg["horizons"])
    h = st.radio("评分周期", hz, format_func=lambda k: cfg["horizons"][k]["label"], horizontal=True, key="score_h")

    tbl = _summary(results, h, asof, old)
    if tbl.empty:
        st.info("截止日之前没有可用的评分。")
        return
    _show_summary(tbl)

    nm = st.radio("查看指数", list(results), horizontal=True, key="score_idx")
    res = results[nm]
    lt = res.latest(h, asof)
    if not lt:
        st.info("该指数在截止日之前没有评分。")
        return
    d = lt["date"]
    ok = lt["composite"] == lt["composite"]
    ag = res.agreement(h, n_days=1)
    ag = ag[ag.index <= d]
    ag_now = ag.iloc[-1] if len(ag) else np.nan
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("综合分", f"{lt['composite']:+.1f}" if ok else "数据不足",
              f"5 日变化 {lt['change5']:+.1f}" if lt["change5"] == lt["change5"] else None, delta_color="off")
    verdict, _, pending = fs.verdict_text(lt["state"], lt["run_up"], lt["run_dn"], cfg["confirm_days"]).partition("（")
    c2.metric("判断", verdict)               # 数值框放不下「中性（偏多待确认 1/3）」，只放结论；待确认进度写在下面的说明里
    c3.metric("权重一致率", "—" if ag_now != ag_now else f"{ag_now:.0%}", "低于 70%：结论依赖权重" if ag_now == ag_now and ag_now < 0.7 else None, delta_color="off")
    c4.metric("数据覆盖", f"{lt['avail']:.0%}", f"低于 {cfg['min_weight_share']:.0%} 不出评分" if lt["avail"] < cfg["min_weight_share"] else None, delta_color="off")
    if not ok:
        st.warning(f"截止 {d.date()} 有数据的因子权重只有 {lt['avail']:.0%}（不足 {cfg['min_weight_share']:.0%}），暂不给出综合分。请看下方「数据覆盖」，必要时到「数据」页补数据。")
    if pending:
        st.caption(f"• {pending.rstrip('）')}：综合分要连续 {cfg['confirm_days']} 天越过 ±{cfg['enter']} 才确认，单日冲高不算结论")
    for n_ in _notes(res, d, h):
        st.caption("• " + n_)

    ft = _factor_table(res, h, d)
    sty = ft.style.format({"权重": "{:.0%}", "综合分位": "{:.0%}", "水平分": "{:+.2f}", "动量分": "{:+.2f}", "因子分": "{:+.2f}", "贡献(点)": "{:+.1f}"}, na_rep="—")
    for c in ("水平分", "动量分", "因子分", "贡献(点)"):
        sty = sty.apply(lambda col: [_col(v) for v in col], subset=[c])
    st.dataframe(sty, hide_index=True, width="stretch", column_config={"主要指标": st.column_config.TextColumn("主要指标", width="large")})
    fig = _contrib_chart(res, h, d)
    if fig is not None:
        st.plotly_chart(fig, width="stretch")

    with st.expander("各指标明细（现值、分位、水平分、动量分）"):
        ct = _component_table(res, h, d)
        sty = ct.style.format({"分位": "{:.0%}", "水平分": "{:+.2f}", "动量分": "{:+.2f}"}, na_rep="—")
        st.dataframe(sty, hide_index=True, width="stretch")

    win = st.radio("走势窗口", list(WIN), index=1, horizontal=True, key="score_win")
    ic = D["idx_close"]
    px = ic[D["indexes"][nm]["code"]].dropna() if D["indexes"][nm]["code"] in ic.columns else None
    fig = _history_chart(res, h, d, WIN[win], px)
    if fig is not None:
        st.plotly_chart(fig, width="stretch")
    fig = _agreement_chart(res, h, d, WIN[win])
    if fig is not None:
        st.plotly_chart(fig, width="stretch")

    st.markdown("**新旧评分并排（最近 10 个交易日）**")
    ov = _old_vs_new(res, h, d, (old or {}).get(nm))
    sty = ov.style.format({"新综合分": "{:+.1f}", "旧综合分(±1平均)": "{:+.2f}"}, na_rep="—")
    for c in ("新综合分", "旧综合分(±1平均)"):
        if c in ov.columns:
            sty = sty.apply(lambda col: [_col(v) for v in col], subset=[c])
    sty = sty.apply(lambda col: [_verdict_col(v) for v in col], subset=["新判断"])
    st.dataframe(sty, hide_index=True, width="stretch")

    with st.expander("④ 融券（只展示，不进评分）"):
        g = D.get("mg", {}).get(nm)
        if si._has(g) and "rq_bal" in g.columns and g["rq_bal"].notna().any():
            r = g["rq_bal"].dropna()
            r = r[r.index <= d]
            cov = g["rq_cov"].dropna().iloc[-1] if "rq_cov" in g.columns and g["rq_cov"].notna().any() else np.nan
            m1, m2 = st.columns(2)
            m1.metric("融券余额（成分股合计）", f"{r.iloc[-1]:,.1f} 亿" if len(r) else "—")
            m2.metric("有融券数据的成分股占比", "—" if cov != cov else f"{cov:.0%}")
            if len(r) > 1:
                fig = go.Figure(go.Scatter(x=r.index, y=r, line=dict(color="#9467bd", width=1.6)))
                fig.update_layout(height=240, margin=dict(t=30, b=10), title="融券余额（亿元）")
                st.plotly_chart(fig, width="stretch")
            st.caption("2023 年起融券门槛、转融通等限制反复收紧，历史口径不连续，所以只展示、不进评分。")
        else:
            st.info("本地缓存里没有融券字段。到「数据」页「3b. 评分用数据」点「补齐融券字段」即可（只重抓缺融券的日期）。")

    with st.expander("数据覆盖：各因子从哪天起有分、窗口内有多少观测"):
        hs = fs.history_summary(res, h)
        last_day = []
        for f in res.applicable:
            ds = [p["s"].dropna().index[-1] for p in res.parts.get(f, []) if p["s"].notna().any()]
            last_day.append(max(ds).date() if ds else None)
        hs["最新数据日"] = last_day
        st.dataframe(hs, hide_index=True, width="stretch")
        st.caption(f"「短历史」= 窗口内有效观测不足 {cfg['window']} 天：分位数只在这些天里排名，参考价值有限。"
                   "到「数据」页「3b. 评分用数据」做深度回补（建议 750 个交易日以上）；之后可运行 `python score_report.py` 看历史检验。")

    with st.expander("方法、权重与限制"):
        _method(cfg)
