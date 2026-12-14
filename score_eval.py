"""评分的历史检验：纯 pandas，只产出汇总统计（不含原始行情），方便贴给别人看。

约定（实盘能做到的最保守口径）
  * t 日收盘后看到评分；ETF 份额、融资融券晚一天披露，所以严格模式下它们滞后 1 个交易日（factor_score.LAG_T1）；
  * t+1 日收盘价入场，持有 h 个交易日：  fwd_h(t) = close(t+1+h) / close(t+1) - 1
  * 相关性用 Spearman 秩相关（IC）。持有期重叠，所以有效样本数约为 N / h，标准误 ≈ 1 / sqrt(N / h)（这是偏乐观的估计）。

检验只用来"否决"（某个因子的方向在不同时间段里来回翻、或综合分不比等权 / 旧版强），不用来拟合权重：
样本太短，回测定不出权重（见 README 的说明）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import factor_score as fs

HOLD_DEFAULT = {"short": (5, 10), "mid": (10, 20, 30)}      # 各评分周期用哪些持有期检验
STATE_NAME = {1: "偏多", 0: "中性", -1: "偏空"}


def forward_returns(px: pd.Series, h: int, entry_lag: int = 1) -> pd.Series:
    """信号日 t 之后：entry_lag 日收盘入场、再持有 h 日的收益。最后 entry_lag + h 天没有结果（空）。"""
    p = pd.Series(px).astype(float).dropna().sort_index()
    return p.shift(-(entry_lag + h)) / p.shift(-entry_lag) - 1.0


def _pair(x: pd.Series, y: pd.Series) -> pd.DataFrame:
    return pd.concat([pd.Series(x, dtype=float), pd.Series(y, dtype=float)], axis=1, keys=["x", "y"]).replace([np.inf, -np.inf], np.nan).dropna()


def _spearman(d: pd.DataFrame) -> float:
    if len(d) < 3 or d["x"].nunique() < 3 or d["y"].nunique() < 3:
        return np.nan
    return float(d["x"].rank().corr(d["y"].rank()))


def rank_ic(x: pd.Series, y: pd.Series, h: int = 1, min_n: int = 60) -> dict:
    """Spearman 秩相关及粗略的显著性（|IC| > 2 倍标准误）。n_eff = n / h：持有期重叠后的有效样本数。"""
    d = _pair(x, y)
    n = len(d)
    out = dict(n=n, ic=np.nan, n_eff=np.nan, se=np.nan, sig=False)
    if n < min_n:
        return out
    ic = _spearman(d)
    if ic != ic:
        return out
    n_eff = max(n / max(int(h), 1), 3.0)
    se = 1.0 / np.sqrt(n_eff)
    return dict(n=n, ic=ic, n_eff=n_eff, se=se, sig=bool(abs(ic) > 2 * se))


def block_ics(x: pd.Series, y: pd.Series, k: int = 3, min_n: int = 30) -> list:
    """把有效样本按时间顺序平均分成 k 段，每段各算一个 IC；某段样本不足则为空。"""
    d = _pair(x, y)
    out = []
    for idx in np.array_split(np.arange(len(d)), k):
        sub = d.iloc[idx]
        out.append(_spearman(sub) if len(sub) >= min_n else np.nan)
    return out


def stability(ics, full_ic: float) -> str:
    """各时间段的 IC 方向是否和全样本一致：稳定 / 1段反向 / 多段反向 / 无法判断。"""
    vals = [v for v in ics if v == v]
    if not vals or full_ic != full_ic or full_ic == 0:
        return "无法判断"
    opposite = sum(1 for v in vals if np.sign(v) != np.sign(full_ic))
    return "稳定" if opposite == 0 else ("1段反向" if opposite == 1 else "多段反向")


def quantile_spread(x: pd.Series, y: pd.Series, q: int = 5, min_n: int = 100) -> dict:
    """按 x 从低到高分成 q 组，各组 y 的均值；spread = 最高组 - 最低组。means 能看出是否单调。"""
    d = _pair(x, y)
    out = dict(n=len(d), top=np.nan, bottom=np.nan, spread=np.nan, means=[np.nan] * q)
    if len(d) < min_n:
        return out
    g = pd.qcut(d["x"].rank(method="first"), q, labels=False)
    m = d.groupby(g)["y"].mean()
    means = [float(m.get(i, np.nan)) for i in range(q)]
    return dict(n=len(d), top=means[-1], bottom=means[0], spread=means[-1] - means[0], means=means)


def bucket_stats(state: pd.Series, fwd: dict) -> pd.DataFrame:
    """偏多 / 中性 / 偏空 各自的天数、占比、之后 h 日的平均收益和上涨占比；最后一行是"全部"（基准）。fwd = {h: 收益序列}。"""
    base = pd.DataFrame({"state": pd.Series(state, dtype=float)})
    for h, r in fwd.items():
        base[h] = r
    base = base.dropna(subset=["state"])
    rows = []
    total = len(base)
    for name, sub in [(STATE_NAME[k], base[base["state"] == k]) for k in (1, 0, -1)] + [("全部", base)]:
        row = {"状态": name, "天数": len(sub), "占比": len(sub) / total if total else np.nan}
        for h in fwd:
            r = sub[h].dropna()
            row[f"后{h}日均值"] = r.mean() if len(r) else np.nan
            row[f"后{h}日上涨占比"] = (r > 0).mean() if len(r) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def run_stats(state: pd.Series, per_year: int = 250) -> dict:
    """状态稳定性：各状态占比、一年切换几次、偏多 / 偏空平均连续几天。切换太频繁的结论没法用。"""
    s = pd.Series(state, dtype=float).dropna()
    if len(s) < 2:
        return {}
    change = s != s.shift()
    changes = int(change.sum() - 1)
    run_id = change.cumsum()
    runs = s.groupby(run_id).agg(["first", "size"])
    return dict(days=len(s), changes=changes, changes_per_year=changes / len(s) * per_year,
                share_bull=float((s == 1).mean()), share_neutral=float((s == 0).mean()), share_bear=float((s == -1).mean()),
                avg_run_bull=float(runs.loc[runs["first"] == 1, "size"].mean()) if (runs["first"] == 1).any() else np.nan,
                avg_run_bear=float(runs.loc[runs["first"] == -1, "size"].mean()) if (runs["first"] == -1).any() else np.nan)


def _ic_block(x: pd.Series, fwd: dict, blocks: int, min_n: int = 60) -> dict:
    out = {}
    for h, r in fwd.items():
        ic = rank_ic(x, r, h, min_n)
        bl = block_ics(x, r, blocks)
        out[h] = dict(ic, blocks=bl, stab=stability(bl, ic["ic"]))
    return out


def evaluate_index(px: pd.Series, res: fs.IndexScore, hkey: str, hold=None, old: pd.Series = None, equal: fs.IndexScore = None,
                   entry_lag: int = 1, blocks: int = 3, agreement_days: int = 250) -> dict:
    """一个指数、一个评分周期（short / mid）的完整检验。px = 指数收盘价；old = 旧版 ±1 平均分序列；equal = 等权对照的评分结果。"""
    hold = tuple(hold or HOLD_DEFAULT[hkey])
    cal = res.cal
    fwd = {h: forward_returns(px, h, entry_lag).reindex(cal) for h in hold}
    h1 = hold[0]
    comp = res.frame[hkey]["composite"]
    out = dict(hold=list(hold), entry_lag=entry_lag, blocks=blocks, weights={f: float(w) for f, w in res.weights[hkey].items()},
               factors={}, composite=dict(ic=_ic_block(comp, fwd, blocks), q={h: quantile_spread(comp, fwd[h]) for h in hold}),
               buckets=bucket_stats(res.frame[hkey]["state"], fwd), runs=run_stats(res.frame[hkey]["state"]))
    for f in res.applicable:
        sc = res.scores[hkey][f]
        out["factors"][f] = dict(first=sc.dropna().index[0].date().isoformat() if sc.notna().any() else None, days=int(sc.notna().sum()),
                                 ic=_ic_block(sc, fwd, blocks), level_ic=rank_ic(res.level[f], fwd[h1], h1), mom_ic=rank_ic(res.mom[hkey][f], fwd[h1], h1))
    if equal is not None:
        eq = equal.frame[hkey]["composite"]
        out["equal"] = dict(ic=_ic_block(eq, fwd, blocks), q={h: quantile_spread(eq, fwd[h]) for h in hold})
    if old is not None and len(old):
        o = pd.Series(old, dtype=float).reindex(cal)
        out["old"] = dict(ic=_ic_block(o, fwd, blocks), q={h: quantile_spread(o, fwd[h]) for h in hold})
    ag = res.agreement(hkey, n_days=agreement_days)
    out["agreement_mean"] = float(ag.mean()) if ag.notna().any() else np.nan
    return out


def veto_list(ev_by_index: dict, hkey: str) -> list:
    """需要警惕的因子：在至少一个指数上，主要持有期的 IC 方向在 ≥2 个时间段里和全样本相反。返回 [(指数, 因子, 说明)]。"""
    out = []
    for nm, per in ev_by_index.items():
        ev = per.get(hkey)
        if not ev:
            continue
        h1 = ev["hold"][0]
        for f, d in ev["factors"].items():
            ic = d["ic"][h1]
            if ic["stab"] == "多段反向":
                out.append((nm, f, f"{fs.NAMES[f]}：{h1} 日 IC {ic['ic']:+.3f}，分 {ev['blocks']} 段里 ≥2 段方向相反"))
    return out
