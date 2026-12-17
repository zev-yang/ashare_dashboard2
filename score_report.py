"""加权评分检验报告：读本地数据，按最保守的口径做历史检验，输出 Markdown + JSON（只含汇总统计，不含行情），并打印一份可直接粘贴的摘要。

用法（在项目目录；建议先在网页「数据」页做过「评分用深度回补」，历史越长越有参考价值）
    python score_report.py                      全部指数；完整报告写到 data/score_report/，并打印摘要
    python score_report.py --paste-only         只打印摘要，不写文件
    python score_report.py --tail 15            另外打印 ② ETF 和 ④ 融资融券 / 融券最近 15 个交易日的原始汇总数（排查数字时用）
    python score_report.py --asof 2026-11-30    截止到某一天（之后的数据一律不用）
    python score_report.py --index 沪深300 --index 中证500
    python score_report.py --no-lag             ETF / 融资融券不滞后一天（偏乐观，只做对照）

口径和局限见 score_eval.py 开头。结论只能是"没有明显矛盾"或"有可疑之处"，证明不了权重最优。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import factor_score as fs
import score_eval as ev
import score_inputs as si
import score_tables as stb

HNAME = {"short": "短期（5–10 日）", "mid": "中期（10–30 日）"}


# ───────────── 汇总 ─────────────
def data_coverage(D: dict) -> pd.DataFrame:
    """每份输入数据的首末日期、有效天数（评分能不能用、历史够不够，一眼看出来）。"""
    rows = []

    def add(name, s, note=""):
        s = pd.Series(s).dropna() if s is not None else pd.Series(dtype=float)
        rows.append({"数据": name, "首日": s.index.min().date() if len(s) else None, "末日": s.index.max().date() if len(s) else None,
                     "有效天数": len(s), "备注": note})

    ic = D["idx_close"]
    for nm, info in D["indexes"].items():
        add(f"指数日线 {nm}", ic[info["code"]] if info["code"] in ic.columns else None)
    sc = D.get("sec_close")
    add("避险板块成分股（任一只有数据的日子）", sc.notna().any(axis=1).astype(float).replace(0.0, np.nan) if si._has(sc) else None,
        f"{sc.shape[1]} 只" if si._has(sc) else "没有数据")
    flow = D.get("flow")
    for nm, codes in D.get("etf_groups", {}).items():
        cols = [c for c in codes if si._has(flow) and c in flow.columns]
        add(f"ETF 净申购 {nm}", flow[cols].sum(axis=1, min_count=1) if cols else None, f"{len(cols)}/{len(codes)} 只" if cols else "没有数据")
    for nm in D["indexes"]:
        g = D.get("mg", {}).get(nm)
        add(f"融资买入占比 {nm}", g["ratio"] if si._has(g) and "ratio" in g.columns else None)
        add(f"融资余额 {nm}", g["bal"] if si._has(g) and "bal" in g.columns else None)
        if si._has(g) and "rq_bal" in g.columns:
            cov = g["rq_cov"].dropna().iloc[-1] if "rq_cov" in g.columns and g["rq_cov"].notna().any() else np.nan
            lv = stb.lending_view(g, g.index.max())
            brk = f"；覆盖率 {lv['cov_before']:.0%} → {lv['cov_now']:.0%}（{lv['since']} 起），更早 {lv['hidden']} 天只含部分成分股、不可比" if lv and lv["hidden"] else ""
            add(f"融券余额 {nm}", g["rq_bal"], (f"仅展示，不评分；最新覆盖 {cov:.0%}" if cov == cov else "仅展示，不评分") + brk)
        t = D.get("rank_tot", {}).get(nm)
        add(f"期指前20席持仓 {nm}", t["net"] if si._has(t) else None)
        b = D.get("basis", {}).get(nm)
        add(f"期指基差 {nm}", b["F"] if si._has(b) and "F" in b.columns else None)
    cb = D.get("cb_series")
    for key, *_rest in si.F6_SPEC:
        add(f"跨境 {key}", cb[key] if si._has(cb) and key in cb.columns else None, "（已前向填充到 A 股日历）" if si._has(cb) and key in cb.columns else "没有数据")
    add("汇率（美元兑人民币）", D.get("fx_rate"))
    return pd.DataFrame(rows)


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5, cwd=Path(__file__).parent)
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa
        return "unknown"


def build_report(D: dict, asof=None, names=None, lag_t1: bool = True, blocks: int = 3, old: dict = None, cfg: dict = None) -> dict:
    """跑一遍完整检验，返回结构化结果（render_markdown / to_json 再把它变成文字）。old：{指数: 旧版六因子面板}，可为空。"""
    cfg = fs.settings(cfg)
    res = si.score_all(D, asof=asof, lag_t1=lag_t1, cfg=cfg, names=names)
    if not res:
        raise ValueError("没有可评分的指数：指数日线太短（不足 30 个交易日）或没有读到。")
    eq = si.score_all(D, asof=asof, lag_t1=lag_t1, cfg=si.equal_weight_cfg(cfg), names=list(res))
    evals = {}
    for nm, r in res.items():
        px = si._upto(D["idx_close"][D["indexes"][nm]["code"]].dropna().sort_index(), asof)
        o = old.get(nm) if old else None
        o_series = o["avg_score"] if si._has(o) and "avg_score" in o.columns else None
        evals[nm] = {h: ev.evaluate_index(px, r, h, old=o_series, equal=eq.get(nm), entry_lag=1, blocks=blocks) for h in cfg["horizons"]}
    cal_all = [r.cal for r in res.values()]
    first, last = min(c[0] for c in cal_all), max(c[-1] for c in cal_all)
    return dict(
        meta=dict(generated=dt.datetime.now().strftime("%Y-%m-%d %H:%M"), asof=str(pd.Timestamp(asof).date()) if asof is not None else None,
                  lag_t1=lag_t1, blocks=blocks, first_date=str(first.date()), last_date=str(last.date()), commit=_git_commit(),
                  n_days={nm: len(r.cal) for nm, r in res.items()},
                  settings={k: cfg[k] for k in ("window", "min_periods", "smooth", "ema_span", "enter", "exit", "confirm_days", "min_weight_share")},
                  weights=cfg["weights"], level_share=cfg["level_share"], horizons={h: cfg["horizons"][h]["mom_windows"] for h in cfg["horizons"]}),
        coverage=data_coverage(D),
        hist={nm: {h: fs.history_summary(r, h) for h in cfg["horizons"]} for nm, r in res.items()},
        latest={h: si.summary_table(res, h, asof, old=old) for h in cfg["horizons"]},
        evals=evals,
        flags={h: ev.veto_list(evals, h) for h in cfg["horizons"]},
    )


# ───────────── 文字输出 ─────────────
def _num(x, spec="{:+.3f}", blank="—"):
    return blank if x is None or x != x else spec.format(x)


def _pct(x, d=2, sign=True):
    return "—" if x is None or x != x else f"{x * 100:{'+' if sign else ''}.{d}f}%"


def _ic(d: dict) -> str:
    return "—" if not d or d["ic"] != d["ic"] else f"{d['ic']:+.3f}{'*' if d['sig'] else ''}"


def _blocks(bl) -> str:
    return " / ".join("—" if v != v else f"{v:+.2f}" for v in bl)


def md_table(rows: list, cols: list = None) -> list:
    if not rows:
        return ["（无数据）"]
    cols = cols or list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        out.append("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")
    return out


def _df_rows(df: pd.DataFrame) -> list:
    return df.astype(object).where(df.notna(), None).to_dict("records") if df is not None and len(df) else []


def _composite_rows(rep: dict) -> list:
    rows = []
    for nm, per in rep["evals"].items():
        for h, e in per.items():
            for hold in e["hold"]:
                row = {"指数": nm, "周期": HNAME[h].split("（")[0], "持有期": f"{hold}日", "新IC": _ic(e["composite"]["ic"][hold]),
                       "等权IC": _ic(e["equal"]["ic"][hold]) if "equal" in e else "—", "旧IC": _ic(e["old"]["ic"][hold]) if "old" in e else "—",
                       "新五分位差": _pct(e["composite"]["q"][hold]["spread"]),
                       "等权五分位差": _pct(e["equal"]["q"][hold]["spread"]) if "equal" in e else "—",
                       "旧五分位差": _pct(e["old"]["q"][hold]["spread"]) if "old" in e else "—",
                       "新IC稳定性": e["composite"]["ic"][hold]["stab"]}
                rows.append(row)
    return rows


def _latest_rows(rep: dict) -> list:
    rows = []
    for h, t in rep["latest"].items():
        for r in _df_rows(t):
            rows.append({"指数": r["指数"], "周期": HNAME[h].split("（")[0], "日期": r["日期"], "综合分": _num(r["综合分"], "{:+.1f}"),
                         "5日变化": _num(r["5日变化"], "{:+.1f}"), "判断": r["判断"], "权重一致率": _num(r["权重一致率"], "{:.0%}"),
                         "数据覆盖": _num(r["数据覆盖"], "{:.0%}"), "旧综合分": _num(r.get("旧综合分(±1平均)"), "{:+.2f}"), "旧判断": r.get("旧判断") or "—"})
    return rows


def _factor_rows(e: dict, hist: pd.DataFrame, compact: bool) -> list:
    holds = e["hold"]
    first_day = {r["因子"]: r["首个有分日"] for r in _df_rows(hist)}
    rows = []
    for f, d in e["factors"].items():
        row = {"因子": fs.NAMES[f], "权重": f"{e['weights'][f]:.0%}"}
        if not compact:
            row["首个有分日"] = first_day.get(fs.NAMES[f], "—")
        for hold in holds[: 2 if compact else None]:
            row[f"IC@{hold}"] = _ic(d["ic"][hold])
            row[f"稳定性@{hold}"] = d["ic"][hold]["stab"]
        if not compact:
            row[f"各段IC@{holds[0]}"] = _blocks(d["ic"][holds[0]]["blocks"])
            row[f"水平IC@{holds[0]}"] = _ic(d["level_ic"])
            row[f"动量IC@{holds[0]}"] = _ic(d["mom_ic"])
        rows.append(row)
    return rows


def _group_rows(e: dict, key: str, label: str) -> list:
    if key not in e:
        return []
    row = {"对照": label}
    for hold in e["hold"]:
        row[f"IC@{hold}"] = _ic(e[key]["ic"][hold])
        row[f"稳定性@{hold}"] = e[key]["ic"][hold]["stab"]
        row[f"五分位差@{hold}"] = _pct(e[key]["q"][hold]["spread"])
    return [row]


def _bucket_rows(e: dict) -> list:
    rows = []
    for r in _df_rows(e["buckets"]):
        row = {"状态": r["状态"], "天数": r["天数"], "占比": _pct(r["占比"], 0, False)}
        for hold in e["hold"]:
            row[f"后{hold}日均值"] = _pct(r[f"后{hold}日均值"])
            row[f"后{hold}日上涨占比"] = _pct(r[f"后{hold}日上涨占比"], 0, False)
        rows.append(row)
    return rows


STAB_SHORT = {"稳定": "稳", "1段反向": "1反", "多段反向": "多反", "无法判断": "?"}


def _matrix(rep: dict, h: str, pos: int) -> list:
    """因子 × 指数 的 IC 矩阵（一个评分周期、一个持有期）。单元格 = IC（* 显著）+ 稳定性（稳 / 1反 / 多反：几段的方向与全样本相反）。"""
    rows = []
    for f in fs.FACTORS:
        row = {"因子": fs.NAMES[f]}
        for nm, per in rep["evals"].items():
            e = per[h]
            hold = e["hold"][pos]
            d = e["factors"].get(f)
            row[nm] = "—" if d is None else f"{_ic(d['ic'][hold])} {STAB_SHORT[d['ic'][hold]['stab']]}"
        rows.append(row)
    for key, label in (("composite", "综合分·新"), ("equal", "综合分·等权"), ("old", "综合分·旧")):
        row = {"因子": label}
        for nm, per in rep["evals"].items():
            e = per[h]
            hold = e["hold"][pos]
            row[nm] = f"{_ic(e[key]['ic'][hold])} {STAB_SHORT[e[key]['ic'][hold]['stab']]}" if key in e else "—"
        rows.append(row)
    return rows


def _compact_bucket_rows(rep: dict, h: str) -> list:
    rows = []
    for nm, per in rep["evals"].items():
        e = per[h]
        a, b = e["hold"][0], e["hold"][-1]
        for r in _df_rows(e["buckets"]):
            row = {"指数": nm, "状态": r["状态"], "天数": r["天数"], "占比": _pct(r["占比"], 0, False), f"后{a}日均值": _pct(r[f"后{a}日均值"]),
                   f"后{a}日上涨占比": _pct(r[f"后{a}日上涨占比"], 0, False)}
            if b != a:
                row[f"后{b}日均值"] = _pct(r[f"后{b}日均值"])
                row[f"后{b}日上涨占比"] = _pct(r[f"后{b}日上涨占比"], 0, False)
            rows.append(row)
    return rows


def _runs_text(e: dict) -> str:
    r = e["runs"]
    if not r:
        return "状态稳定性：样本太少"
    return (f"状态稳定性：每年切换 {r['changes_per_year']:.1f} 次；偏多平均连续 {_num(r['avg_run_bull'], '{:.1f}')} 天、偏空 {_num(r['avg_run_bear'], '{:.1f}')} 天；"
            f"占比 偏多 {r['share_bull']:.0%} / 中性 {r['share_neutral']:.0%} / 偏空 {r['share_bear']:.0%}")


def render_markdown(rep: dict, compact: bool = False) -> str:
    m = rep["meta"]
    L = []
    L.append("# 加权评分检验" + ("摘要" if compact else "报告"))
    L.append("")
    lo, hi = min(m["n_days"].values()), max(m["n_days"].values())
    L.append(f"- 生成：{m['generated']}　代码版本：{m['commit']}　数据：{m['first_date']} ~ {m['last_date']}"
             f"（各指数 {lo if lo == hi else f'{lo}–{hi}'} 个交易日）" + (f"，截止 {m['asof']}" if m["asof"] else ""))
    L.append(f"- 口径：t 日收盘后看到评分" + ("（ETF / 融资融券滞后 1 日）" if m["lag_t1"] else "（ETF / 融资融券**未**滞后，偏乐观）")
             + "，t+1 日收盘入场，持有 h 日；IC = Spearman 秩相关，`*` = 超过 2 倍标准误（有效样本 ≈ N/h）；"
             f"样本按时间分 {m['blocks']} 段，看方向是否稳定。")
    s = m["settings"]
    L.append(f"- 参数：分位窗口 {s['window']} 日（至少 {s['min_periods']}），平滑 {s['smooth']} 日，综合分 EMA {s['ema_span']} 日，"
             f"±{s['enter']} 连续 {s['confirm_days']} 日确认、回到 ±{s['exit']} 内解除，可用权重 < {s['min_weight_share']:.0%} 记数据不足。")
    for h, w in m["weights"].items():
        L.append(f"- 权重 · {HNAME[h]} · 动量窗口 {m['horizons'][h][0]} / {m['horizons'][h][1]} 日：" + "　".join(f"{fs.NAMES[f][0]}{w[f]:.0%}" for f in fs.FACTORS))
    L.append("- 提醒：这些权重是判断，不是拟合结果；检验只用来否决（方向不稳、不比等权 / 旧版强），不用来挑权重。")
    L.append("")
    L.append("## 0. 摘要")
    L.append("")
    L.append("### 0.1 综合分：新 vs 等权 vs 旧（±1 平均）")
    L.append("`五分位差` = 综合分最高 20% 的日子减最低 20% 的日子，之后 h 日的平均收益差。")
    L.append("")
    L += md_table(_composite_rows(rep))
    L.append("")
    L.append("### 0.2 需要警惕的因子（方向在 ≥2 个时间段里与全样本相反）")
    L.append("")
    any_flag = False
    for h, fl in rep["flags"].items():
        for nm, f, txt in fl:
            any_flag = True
            L.append(f"- {nm} · {HNAME[h].split('（')[0]}：{txt}")
    if not any_flag:
        L.append("- 没有。")
    L.append("")
    L.append("### 0.3 最新评分")
    L.append("")
    L += md_table(_latest_rows(rep))
    L.append("")
    if not compact:
        L.append("## 1. 数据覆盖")
        L.append("")
        L += md_table(_df_rows(rep["coverage"]))
        L.append("")
    if compact:
        L.append("## 1. 因子 × 指数：IC（`*` 显著）与方向稳定性（稳 = 各段方向一致；1反 / 多反 = 1 段 / 多段与全样本相反）")
        for h, hn in HNAME.items():
            holds = next(iter(rep["evals"].values()))[h]["hold"]
            for pos in sorted({0, len(holds) - 1}):
                L.append("")
                L.append(f"### {hn} · 持有 {holds[pos]} 日")
                L.append("")
                L += md_table(_matrix(rep, h, pos))
        L.append("")
        L.append("## 2. 综合分状态分组：偏多 / 中性 / 偏空 的日子，之后的平均收益（对比「全部」）")
        for h, hn in HNAME.items():
            L.append("")
            L.append(f"### {hn}")
            L.append("")
            L += md_table(_compact_bucket_rows(rep, h))
            L.append("")
            L.append("权重一致率（近 250 日平均）与状态切换：" + "；".join(
                f"{nm} {_num(per[h]['agreement_mean'], '{:.0%}')}、{per[h]['runs'].get('changes_per_year', float('nan')):.1f} 次/年" for nm, per in rep["evals"].items()))
    else:
        L.append("## 2. 分指数检验")
        for nm, per in rep["evals"].items():
            for h, e in per.items():
                L.append("")
                L.append(f"### {nm} · {HNAME[h]}")
                L.append("")
                L.append(f"权重一致率（近 250 日平均）：{_num(e['agreement_mean'], '{:.0%}')}　｜　{_runs_text(e)}")
                L.append("")
                L += md_table(_factor_rows(e, rep["hist"][nm][h], False))
                L.append("")
                L += md_table(_group_rows(e, "composite", "新综合分") + _group_rows(e, "equal", "等权综合分") + _group_rows(e, "old", "旧综合分（±1 平均）"))
                L.append("")
                L += md_table(_bucket_rows(e))
    if not compact:
        L.append("")
        L.append("## 3. 各因子历史长度（窗口内有效观测不足窗口长度的标「短历史」，其分位数参考价值有限）")
        for nm, per in rep["hist"].items():
            L.append("")
            L.append(f"### {nm}")
            L.append("")
            L += md_table(_df_rows(next(iter(per.values()))))
    L.append("")
    return "\n".join(L)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, pd.DataFrame):
        return _clean(_df_rows(o))
    if isinstance(o, (np.floating, float)):
        return None if o != o or o in (np.inf, -np.inf) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, dt.date, dt.datetime)):
        return str(o)[:10]
    return o


def to_json(rep: dict) -> str:
    return json.dumps(_clean(rep), ensure_ascii=False, indent=1)


# ───────────── 排查用：最近几天的原始汇总数 ─────────────
def tail_diagnostics(D: dict, names=None, n: int = 15) -> str:
    """② ETF、④ 融资 / 融券最近 n 个交易日的汇总数（组合计，亿元；不含行情）。数字对不上时，贴这一段就能看出是数据问题还是计算问题。
    ETF 另列：最近 5 个交易日份额完全没变的只数（份额数据停更时，净申购会被算成 0）、近 20 日净申购贡献最大的 3 只。"""
    L = ["## 排查：最近 %d 个交易日的原始汇总数" % n, ""]
    flow, aum = D.get("flow"), D.get("aum")
    for nm in (names or list(D["indexes"])):
        L += [f"### {nm}", ""]
        codes = [c for c in D.get("etf_groups", {}).get(nm, []) if si._has(flow) and c in flow.columns]
        if codes:
            f = flow[codes].sum(axis=1, min_count=1)
            a = aum[codes].sum(axis=1, min_count=1)
            a_al = a.reindex(a.index.union(f.index)).sort_index().ffill().reindex(f.index)
            n5 = f.rolling(5, min_periods=5).sum() / a_al.shift(5).where(lambda x: x > 0)
            n20 = f.rolling(20, min_periods=20).sum() / a_al.shift(20).where(lambda x: x > 0)
            t = pd.DataFrame({"日期": f.index.date, "净申购(亿)": f.round(2), "规模(亿)": a_al.round(1),
                              "5日净申购/规模": n5.map(lambda v: "" if v != v else f"{v:+.2%}"),
                              "20日净申购/规模": n20.map(lambda v: "" if v != v else f"{v:+.2%}")}).tail(n)
            L.append(f"**② ETF（{len(codes)} 只）**")
            L += md_table(_df_rows(t))
            fl = flow[codes].tail(5)
            frozen = [c for c in codes if fl[c].notna().any() and (fl[c].fillna(0) == 0).all()]
            L.append("")
            L.append(f"- 最近 5 个交易日份额完全没变的 ETF：{len(frozen)}/{len(codes)} 只" + (f"（{', '.join(frozen)}）" if frozen else ""))
            top = flow[codes].tail(20).sum().sort_values(key=lambda x: -x.abs()).head(3)
            L.append("- 近 20 日净申购绝对值最大的 3 只（亿）：" + "，".join(f"{c} {v:+.1f}" for c, v in top.items()))
            L.append(f"- 份额数据最后一个日期：{flow[codes].dropna(how='all').index[-1].date()}")
        else:
            L.append("**② ETF**：没有数据")
        L.append("")
        g = D.get("mg", {}).get(nm)
        if si._has(g):
            cols = [c for c in ("ratio", "bal", "rq_bal", "rq_cov") if c in g.columns]
            t = g[cols].tail(n).copy()
            t.insert(0, "日期", t.index.date)
            t = t.rename(columns={"ratio": "融资买入占比", "bal": "融资余额(亿)", "rq_bal": "融券余额(亿)", "rq_cov": "融券覆盖"})
            for c, fmt in (("融资买入占比", "{:.2%}"), ("融券覆盖", "{:.0%}")):
                if c in t.columns:
                    t[c] = t[c].map(lambda v, fmt=fmt: "" if v != v else fmt.format(v))
            for c in ("融资余额(亿)", "融券余额(亿)"):
                if c in t.columns:
                    t[c] = t[c].round(1)
            L.append("**④ 融资 / 融券**")
            L += md_table(_df_rows(t))
            if "rq_bal" in g.columns:
                r = g["rq_bal"].dropna()
                L.append("")
                L.append(f"- 融券余额：最后一个有值的日期 {r.index[-1].date() if len(r) else '—'}，最近 60 个有值日的最大 / 最小 "
                         f"{(r.tail(60).max() if len(r) else float('nan')):.1f} / {(r.tail(60).min() if len(r) else float('nan')):.1f} 亿")
        else:
            L.append("**④ 融资 / 融券**：没有数据")
        L.append("")
    return "\n".join(L)


# ───────────── 命令行 ─────────────
def _parse(argv=None):
    p = argparse.ArgumentParser(description="加权评分检验报告（只输出汇总统计）")
    p.add_argument("--asof", help="统计截止日 YYYY-MM-DD，默认用到最新数据")
    p.add_argument("--index", action="append", help="只检验这个指数（可重复），默认全部")
    p.add_argument("--no-lag", action="store_true", help="ETF / 融资融券不滞后一天（偏乐观，只做对照）")
    p.add_argument("--blocks", type=int, default=3, help="把样本分成几段看方向是否稳定（默认 3）")
    p.add_argument("--out", help="输出目录，默认 data/score_report/")
    p.add_argument("--paste-only", action="store_true", help="只打印可粘贴的摘要，不写文件")
    p.add_argument("--tail", type=int, metavar="N", help="另外打印 ② ETF、④ 融资 / 融券最近 N 个交易日的原始汇总数，用来排查数字")
    return p.parse_args(argv)


def _utf8_stdout():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa
            pass


def main(argv=None) -> int:
    args = _parse(argv)
    _utf8_stdout()
    import config
    asof = pd.Timestamp(args.asof) if args.asof else None
    names = args.index
    if names:
        bad = [n for n in names if n not in config.INDEXES]
        if bad:
            print(f"没有这个指数：{', '.join(bad)}。可选：{', '.join(config.INDEXES)}")
            return 2
    try:
        D = si.build_data(asof=asof, progress=lambda msg: print(f"… {msg}", file=sys.stderr))
        try:
            old = si.old_composites(D, asof=asof, lag_t1=not args.no_lag)
        except Exception as e:  # noqa  旧版对照失败不影响主体
            print(f"（旧版综合分对照没算出来：{type(e).__name__}: {e}）", file=sys.stderr)
            old = None
        rep = build_report(D, asof=asof, names=names, lag_t1=not args.no_lag, blocks=args.blocks, old=old)
    except ValueError as e:
        print(f"无法生成报告：{e}")
        return 2
    if not args.paste_only:
        out = Path(args.out) if args.out else config.DATA_ROOT / "score_report"
        out.mkdir(parents=True, exist_ok=True)
        stem = f"score_report_{rep['meta']['last_date'].replace('-', '')}{'_nolag' if args.no_lag else ''}"
        (out / f"{stem}.md").write_text(render_markdown(rep), encoding="utf-8")
        (out / f"{stem}.json").write_text(to_json(rep), encoding="utf-8")
        print(f"完整报告已写入：{out / (stem + '.md')}（以及同名 .json）\n")
    print("=" * 30 + " 可粘贴摘要（只有汇总统计，没有行情数据） " + "=" * 30)
    print(render_markdown(rep, compact=True))
    if args.tail:
        print()
        print(tail_diagnostics(D, names=names, n=max(1, min(args.tail, 60))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
