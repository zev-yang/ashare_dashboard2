"""加权评分的表格整理（不依赖 Streamlit）：页面（score_ui.py）和 AI 快照（ai_snapshot.py）共用，保证两边数字、提示完全一致。"""
from __future__ import annotations

import numpy as np
import pandas as pd

import factor_score as fs
import score_inputs as si


def last_at(s: pd.Series, d, max_back: int = 7):
    """某序列在 d 当天或之前最近一个有效值：(值, 日期)。离 d 超过 max_back 个自然日视为没有。"""
    if s is None or not len(s):
        return np.nan, None
    s = s[s.index <= d].dropna()
    if s.empty or (d - s.index[-1]).days > max_back:
        return np.nan, None
    return s.iloc[-1], s.index[-1]


def fmt_value(fmt: str, v) -> str:
    return "—" if v is None or v != v else fmt.format(v)


def notes(res: fs.IndexScore, d, h: str) -> list:
    out = []
    fl = res.flags.loc[d] if d in res.flags.index else None
    if fl is not None:
        if fl["etf_extreme"]:
            out.append(f"② ETF 极端申赎（疑似护盘/清仓）仍在 20 日净申购里（极端读数后 {res.cfg.get('etf_extreme_hold', 20)} 个交易日内），② 记 0")
        if fl["f1_crowd"]:
            out.append("① 防御拥挤（相对强弱分位 ≤20%），水平分回升")
        if fl["f4_crowd"]:
            out.append("④ 融资拥挤（买入占比分位 ≥80%），水平分回落")
    hs = fs.history_summary(res, h)
    short = [r["因子"] for _, r in hs.iterrows() if r["短历史"]]
    if short:
        out.append(f"短历史（窗口内观测不足 {res.cfg['window']} 天）：{'、'.join(short)}")
    return out


def summary_with_notes(results: dict, h: str, asof, old) -> pd.DataFrame:
    t = si.summary_table(results, h, asof, old=old)
    if t.empty:
        return t
    hints = []
    for _, r in t.iterrows():
        res, n = results[r["指数"]], []
        if r["数据覆盖"] == r["数据覆盖"] and r["数据覆盖"] < res.cfg["min_weight_share"]:
            n.append("数据不足")
        if r["权重一致率"] == r["权重一致率"] and r["权重一致率"] < 0.7:
            n.append("结论依赖权重")
        n += [x.split("（")[0] for x in notes(res, pd.Timestamp(r["日期"]), h)]
        hints.append("；".join(n))
    t["提示"] = hints
    return t


def factor_table(res: fs.IndexScore, h: str, d) -> pd.DataFrame:
    rows = []
    for f in res.applicable:
        parts = res.parts.get(f, [])
        vals = []
        for p in parts:
            v, vd = last_at(p["show"], d)
            vals.append(f"{p['name']} {fmt_value(p['fmt'], v)}")
        pcts = [(p["w"], last_at(p["p"], d)[0]) for p in parts]
        pcts = [(w, x) for w, x in pcts if x == x]
        pc = sum(w * x for w, x in pcts) / sum(w for w, _ in pcts) if pcts else np.nan
        rows.append({"因子": fs.NAMES[f], "权重": res.weights[h][f], "主要指标": "｜".join(vals) if vals else "无数据", "综合分位": pc,
                     "水平分": res.level.at[d, f], "动量分": res.mom[h].at[d, f], "因子分": res.scores[h].at[d, f],
                     "贡献(点)": res.contrib[h].at[d, f]})
    return pd.DataFrame(rows)
