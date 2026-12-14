"""加权评分：纯计算，不依赖网页、不联网，便于单测。

取代"每个因子只记 +1 / 0 / -1 再取平均"的做法。每个因子都由若干"状态序列"（方向已调成越大越偏多）组成：
    水平分 = 当前值在过去 window 个交易日里的百分位（0~1），映射到 -1~+1（①④ 还有拥挤度规则）
    动量分 = 近期变化（短 / 长两个窗口）的百分位，映射到 -1~+1
    因子分 = 水平占比 × 水平分 + (1 - 水平占比) × 动量分
    综合分 = Σ 权重 × 因子分 × 100（-100~+100）→ 3 日指数平滑 → 连续 3 天超过阈值才确认偏多 / 偏空
再给出"权重敏感度"：随机换很多组权重，结论还一致的比例；比例低说明这天的结论很依赖权重，不要太信。

所有量都只往回看（滚动窗口、指数平滑、状态机都是因果的）：把未来的数据截掉，过去每一天的结果不会变。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FACTORS = ("f1", "f2", "f3", "f4", "f5", "f6", "f7")
NAMES = {"f1": "① 避险板块", "f2": "② ETF资金", "f3": "③ 期指持仓", "f4": "④ 融资融券",
         "f5": "⑤ 均线", "f6": "⑥ 跨境资金", "f7": "⑦ 汇率"}
SSE50_SKIP = ("f1", "f6")            # 上证50 与防御板块 / 跨境资金的成分高度重合，不计这两项（与旧综合得分一致）
LAG_T1 = {"f2": 1, "f4": 1}          # ETF 份额、融资融券次日早晨才披露：严格回测时滞后一个交易日
STATE_TEXT = {1: "偏多", -1: "偏空", 0: "中性"}
WARMUP = 250                        # agreement(n_days=…) 额外往前多算的天数


def settings(cfg: dict = None) -> dict:
    """config.SCORE 为底，cfg 里给的键覆盖它（测试和 score_report.py 的命令行参数用）。"""
    import config
    out = dict(config.SCORE)
    out.update(cfg or {})
    return out


@dataclass
class Component:
    """因子里的一个状态序列。s 必须已经调成"越大越偏多"；show 是页面上给人看的原始值。"""
    name: str
    s: pd.Series
    w: float = 1.0                      # 因子内部权重
    crowd: str = None                   # "upper"：值极高时拥挤（如融资买入占比）；"lower"：值极低时拥挤（如防御相对强弱取反）
    show: pd.Series = None
    fmt: str = "{:+.3f}"


# ───────────── 基础积木 ─────────────
def _clean(s: pd.Series) -> pd.Series:
    s = pd.Series(s).astype(float).replace([np.inf, -np.inf], np.nan)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def pct_rank(s: pd.Series, window: int, min_periods: int) -> pd.Series:
    """滚动百分位：当前值在过去 window 个值（含当前）里的名次 ÷ 个数，范围 (0, 1]；有效值不足 min_periods 时为空。"""
    return s.rolling(window, min_periods=min(min_periods, window)).rank(pct=True)


def _slide(p: pd.Series, start: float, floor: float) -> pd.Series:
    """百分位 > start 之后，水平分不再继续涨，而是从 2*start-1（=+0.6）线性滑到 floor（=-0.6，百分位 100% 时）。"""
    top = 2.0 * start - 1.0
    slope = (top - floor) / (1.0 - start)
    return pd.Series(np.where(p > start, top - (p - start) * slope, 2.0 * p - 1.0), index=p.index)


def level_from_pct(p: pd.Series, crowd: str = None, start: float = 0.8, floor: float = -0.6) -> pd.Series:
    """百分位 → 水平分（-1~+1）。crowd="upper"：极高值拥挤，高端回落；"lower"：极低值拥挤，低端回升（镜像）。"""
    if crowd == "upper":
        return _slide(p, start, floor)
    if crowd == "lower":
        return -_slide(1.0 - p, start, floor)
    return 2.0 * p - 1.0


def _wavg(series, weights, min_share: float = 0.0) -> pd.Series:
    """按权重平均，忽略空值并把权重重新归一；可用权重占比低于 min_share 时记为空。"""
    df = pd.concat(list(series), axis=1)
    w = np.asarray(weights, float)
    ok = df.notna().to_numpy()
    den = (ok * w).sum(axis=1)
    num = np.where(ok, df.to_numpy(float), 0.0) @ w
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where((den > 0) & (den / w.sum() >= min_share - 1e-12), num / den, np.nan)
    return pd.Series(out, index=df.index)


def eval_component(c: Component, cfg: dict) -> dict:
    """一个状态序列 → 百分位、水平分、各期动量分。动量 = 平滑后序列 k 日差分的百分位（短、长两个窗口按 mom_blend 混合）。"""
    s = _clean(c.s)
    sm = s.rolling(cfg["smooth"], min_periods=cfg["smooth"]).mean()
    win, mp = cfg["window"], cfg["min_periods"]
    p = pct_rank(sm, win, mp)
    lvl = level_from_pct(p, c.crowd, cfg["crowd_start"], cfg["crowd_floor"])
    cache, mom, mom_p = {}, {}, {}
    for h, spec in cfg["horizons"].items():
        ps = []
        for k in spec["mom_windows"]:
            if k not in cache:
                cache[k] = pct_rank(sm.diff(k), win, mp)
            ps.append(cache[k])
        mom_p[h] = _wavg(ps, cfg["mom_blend"])
        mom[h] = 2.0 * mom_p[h] - 1.0
    return dict(name=c.name, w=c.w, crowd=c.crowd, s=s, sm=sm, p=p, lvl=lvl, mom=mom, mom_p=mom_p,
                show=(_clean(c.show) if c.show is not None else s), fmt=c.fmt)


def eval_factor(comps: list, cfg: dict, level_share: float):
    """一个因子的若干状态序列 → (部件明细, 水平分, {期: 动量分}, {期: 因子分})，都在各自的日历上。"""
    parts = [eval_component(c, cfg) for c in comps if c is not None and c.s is not None and len(c.s)]
    if not parts:
        return [], pd.Series(dtype=float), {h: pd.Series(dtype=float) for h in cfg["horizons"]}, {h: pd.Series(dtype=float) for h in cfg["horizons"]}
    w = [p["w"] for p in parts]
    lvl = _wavg([p["lvl"] for p in parts], w, min_share=0.5)
    mom = {h: _wavg([p["mom"][h] for p in parts], w, min_share=0.5) for h in cfg["horizons"]}
    score = {h: (level_share * lvl + (1.0 - level_share) * mom[h]) for h in cfg["horizons"]}      # 水平、动量缺一个就是空
    return parts, lvl, mom, score


def equalize(scores: pd.DataFrame, window: int = 250, min_periods: int = 60, clip=(0.75, 1.35)) -> pd.DataFrame:
    """让各因子分的波动幅度一致：除以自己过去 window 日的标准差，再乘以各因子标准差的均值（都只用当时已知的数据）。
    作用：拥挤度规则会压缩①④的波动，不处理的话它们的实际影响会小于名义权重。倍数限制在 clip 之内，历史不够时不调整。"""
    sd = scores.rolling(window, min_periods=min_periods).std()
    target = sd.mean(axis=1)
    mult = sd.rdiv(target, axis=0).replace([np.inf, -np.inf], np.nan).clip(*clip).fillna(1.0)
    return (scores * mult).clip(-1.0, 1.0)


# ───────────── 综合分、状态机、权重敏感度 ─────────────
def composite_matrix(vals: np.ndarray, ok: np.ndarray, W: np.ndarray, min_share: float, span: int) -> np.ndarray:
    """vals/ok：T×n 的因子分和"是否有数据"；W：K×n，每行一组权重（和为 1）。返回 T×K 的综合分（-100~+100，已指数平滑）。
    某天有数据的因子权重占比 < min_share 时为空。基准权重和敏感度的随机权重走的是同一段代码。"""
    num = vals @ W.T
    den = ok.astype(float) @ W.T
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = np.where(den >= min_share - 1e-12, 100.0 * num / den, np.nan)
    ema = pd.DataFrame(raw).ewm(span=span, adjust=False).mean().to_numpy()      # 空值位置会沿用前值，下面再抹掉
    return np.where(np.isnan(raw), np.nan, ema), raw, den


def states_matrix(X: np.ndarray, enter: float, exit_: float, days: int):
    """偏多/偏空状态机（对每一列独立）：连续 days 天 > +enter 才确认偏多，回落到 +exit 以下才解除；偏空对称。
    返回 (状态 T×K：+1/0/-1/空, 连续超过 +enter 的天数, 连续低于 -enter 的天数)。空值会让计数和状态归零重来。"""
    T, K = X.shape
    st, up, dn = np.full((T, K), np.nan), np.zeros((T, K)), np.zeros((T, K))
    cur, ru, rd = np.zeros(K), np.zeros(K), np.zeros(K)
    for t in range(T):
        v = X[t]
        bad = np.isnan(v)
        ru = np.where(v > enter, ru + 1, 0.0)
        rd = np.where(v < -enter, rd + 1, 0.0)
        cur = np.where(ru >= days, 1.0, np.where(rd >= days, -1.0,
                       np.where((cur == 1) & (v < exit_), 0.0, np.where((cur == -1) & (v > -exit_), 0.0, cur))))
        cur = np.where(bad, 0.0, cur)
        st[t], up[t], dn[t] = np.where(bad, np.nan, cur), ru, rd
    return st, up, dn


def sample_weights(n: int, k: int, lo: float, hi: float, rng) -> np.ndarray:
    """随机抽 k 组权重：每组 n 个、和为 1、每个都落在 [lo, hi]（Dirichlet 抽样后剔除越界的）。"""
    lo, hi = min(lo, 0.5 / n), max(hi, 1.5 / n)
    out = np.empty((0, n))
    for _ in range(200):
        w = rng.dirichlet(np.full(n, 3.0), size=max(4 * k, 64))
        out = np.vstack([out, w[(w >= lo).all(axis=1) & (w <= hi).all(axis=1)]])
        if len(out) >= k:
            return out[:k]
    w = np.clip(rng.dirichlet(np.full(n, 3.0), size=k), lo, hi)                      # 极端设置下的兜底
    return w / w.sum(axis=1, keepdims=True)


def agreement(scores: pd.DataFrame, base_w: pd.Series, cfg: dict, n_days: int = None, seed: int = 20260101) -> pd.Series:
    """权重敏感度：随机抽 cfg["sens_sets"] 组权重重算结论，返回每天"与默认权重结论一致的比例"（0~1）。
    n_days 不为空时只算最近 n_days 天（前面多带 WARMUP 天让平滑和状态机预热），页面用它省时间；
    预热后的状态和全历史算出来的状态只会在极少见的"很久以前触发、之后一直卡在 +10~+25 之间"的情形下不同。"""
    cols = [c for c in scores.columns if c in base_w.index]
    if not cols:
        return pd.Series(np.nan, index=scores.index)
    S = scores[cols]
    if n_days:
        S = S.iloc[-(n_days + WARMUP):]
    vals, ok = np.nan_to_num(S.to_numpy(float)), S.notna().to_numpy()
    wb = (base_w[cols] / base_w[cols].sum()).to_numpy(float)[None, :]
    rng = np.random.default_rng(seed)
    lo, hi = cfg["sens_bounds"]
    W = np.vstack([wb, sample_weights(len(cols), int(cfg["sens_sets"]), lo, hi, rng)])
    comp, _, _ = composite_matrix(vals, ok, W, cfg["min_weight_share"], cfg["ema_span"])
    st, _, _ = states_matrix(comp, cfg["enter"], cfg["exit"], cfg["confirm_days"])
    same = (st[:, 1:] == st[:, [0]]).mean(axis=1)
    out = pd.Series(np.where(np.isnan(st[:, 0]), np.nan, same), index=S.index)
    return out.iloc[-n_days:] if n_days else out


# ───────────── 一个指数的完整评分 ─────────────
@dataclass
class IndexScore:
    cal: pd.DatetimeIndex
    applicable: list
    weights: dict                      # 期 -> Series（在适用因子上归一，和为 1）
    parts: dict                        # 因子 -> 状态序列明细（百分位、水平分、动量分…）
    level: pd.DataFrame                # 因子水平分（对齐到指数日历）
    mom: dict                          # 期 -> 因子动量分
    raw_scores: dict                   # 期 -> 因子分（归一前）
    scores: dict                       # 期 -> 因子分（最终：归一 + ② 极端事件记 0），-1~+1
    frame: dict                        # 期 -> raw / composite / avail / state / run_up / run_dn
    contrib: dict                      # 期 -> 各因子对综合分（未平滑）的贡献点数，加起来 = raw
    flags: pd.DataFrame                # etf_extreme / f1_crowd / f4_crowd
    cfg: dict = field(default_factory=dict)

    def agreement(self, h: str, n_days: int = None) -> pd.Series:
        return agreement(self.scores[h], self.weights[h], self.cfg, n_days)

    def latest(self, h: str, asof=None) -> dict:
        """某一天的综合分、状态、5 日变化、数据覆盖率（页面和报告共用）。"""
        f = self.frame[h]
        f = f[f.index <= pd.Timestamp(asof)] if asof is not None else f
        if f.empty:
            return {}
        last = f.iloc[-1]
        prev = f["composite"].iloc[-6] if len(f) > 5 else np.nan
        return dict(date=f.index[-1], composite=last["composite"], raw=last["raw"], state=last["state"], avail=last["avail"],
                    change5=(last["composite"] - prev) if pd.notna(prev) else np.nan,
                    run_up=int(last["run_up"]), run_dn=int(last["run_dn"]))


def verdict_text(state, run_up=0, run_dn=0, days: int = 3) -> str:
    """状态 → 页面上的文字。中性但已连续超过阈值 1~2 天的，注明"待确认 n/3"，避免把单日冲高当结论。"""
    if state is None or state != state:
        return "数据不足"
    if state > 0:
        return "偏多"
    if state < 0:
        return "偏空"
    if run_up > 0:
        return f"中性（偏多待确认 {int(run_up)}/{days}）"
    if run_dn > 0:
        return f"中性（偏空待确认 {int(run_dn)}/{days}）"
    return "中性"


def _align(s: pd.Series, cal: pd.DatetimeIndex, lag: int) -> pd.Series:
    """对齐到指数交易日历。实盘：允许沿用前一天的值一天（融资/ETF 份额常晚一天披露）；严格回测：整体滞后 lag 天。"""
    r = s.reindex(cal)
    return r.shift(lag) if lag else r.ffill(limit=1)


def score_index(inputs: dict, cal, cfg: dict = None, *, lag_t1: bool = False, skip=(), etf_extreme: pd.Series = None) -> IndexScore:
    """inputs：因子 -> [Component, ...]（缺的因子给空列表或不给）；cal：该指数的交易日历；skip：不计的因子（上证50 = f1、f6）。
    lag_t1=True 用于严格历史检验：ETF / 融资融券滞后一个交易日。etf_extreme：② 的政策资金事件标记（该日 ② 记 0）。"""
    cfg = settings(cfg)
    cal = pd.DatetimeIndex(cal)
    hz = list(cfg["horizons"])
    app = [f for f in FACTORS if f not in skip]
    parts, lvl, mom, raw = {}, {}, {h: {} for h in hz}, {h: {} for h in hz}
    for f in app:
        lag = LAG_T1.get(f, 0) if lag_t1 else 0
        ps, l, m, sc = eval_factor(inputs.get(f, []), cfg, cfg["level_share"][f])
        parts[f] = ps
        lvl[f] = _align(l, cal, lag) if len(l) else pd.Series(np.nan, index=cal)
        for h in hz:
            mom[h][f] = _align(m[h], cal, lag) if len(m[h]) else pd.Series(np.nan, index=cal)
            raw[h][f] = _align(sc[h], cal, lag) if len(sc[h]) else pd.Series(np.nan, index=cal)
    level = pd.DataFrame(lvl, index=cal)[app]

    ext = pd.Series(False, index=cal)
    if etf_extreme is not None and len(etf_extreme):
        e = etf_extreme.astype(float).reindex(cal)                                # 先转成 0/1/空，避免 object 列的 ffill 告警
        e = e.shift(LAG_T1["f2"]) if lag_t1 else e.ffill(limit=1)
        ext = e.eq(1.0)
    flags = pd.DataFrame({"etf_extreme": ext, "f1_crowd": False, "f4_crowd": False}, index=cal)
    for f, col, crowd in (("f1", "f1_crowd", "lower"), ("f4", "f4_crowd", "upper")):
        for p in parts.get(f, []):
            if p["crowd"] == crowd:
                pp = p["p"].reindex(cal)
                flags[col] |= ((pp <= 1 - cfg["crowd_start"]) if crowd == "lower" else (pp >= cfg["crowd_start"])).fillna(False)

    out_scores, out_raw, out_mom, out_frame, out_contrib, out_w = {}, {}, {}, {}, {}, {}
    for h in hz:
        r = pd.DataFrame(raw[h], index=cal)[app]
        s = equalize(r, cfg["window"]) if cfg["equalize"] else r.copy()
        if "f2" in s.columns:
            s.loc[ext & s["f2"].notna(), "f2"] = 0.0                         # 政策资金（护盘）事件：② 不当作信号
        w = pd.Series({f: cfg["weights"][h][f] for f in app}, dtype=float)
        w = w / w.sum()
        comp, rawc, den = composite_matrix(np.nan_to_num(s.to_numpy(float)), s.notna().to_numpy(), w.to_numpy(float)[None, :],
                                           cfg["min_weight_share"], cfg["ema_span"])
        st, up, dn = states_matrix(comp, cfg["enter"], cfg["exit"], cfg["confirm_days"])
        out_frame[h] = pd.DataFrame({"raw": rawc[:, 0], "composite": comp[:, 0], "avail": den[:, 0], "state": st[:, 0],
                                     "run_up": up[:, 0], "run_dn": dn[:, 0]}, index=cal)
        c = s.fillna(0.0).mul(w, axis=1).mul(100.0).div(out_frame[h]["avail"].where(out_frame[h]["avail"] > 0), axis=0)
        c.loc[out_frame[h]["raw"].isna().to_numpy()] = np.nan                  # 综合分为空的日子不给贡献
        out_contrib[h] = c
        out_scores[h], out_raw[h], out_mom[h], out_w[h] = s, r, pd.DataFrame(mom[h], index=cal)[app], w
    return IndexScore(cal=cal, applicable=app, weights=out_w, parts=parts, level=level, mom=out_mom, raw_scores=out_raw,
                      scores=out_scores, frame=out_frame, contrib=out_contrib, flags=flags, cfg=cfg)


def history_summary(res: IndexScore, h: str) -> pd.DataFrame:
    """每个因子：第一次有分的日期、有分的天数、最新一天窗口内有多少个有效观测（不足 window = 短历史）。"""
    rows = []
    for f in res.applicable:
        s = res.scores[h][f].dropna()
        ps = res.parts.get(f, [])
        n_win = max([int(p["sm"].tail(res.cfg["window"]).notna().sum()) for p in ps], default=0)
        rows.append({"因子": NAMES[f], "首个有分日": s.index[0].date() if len(s) else None, "有分天数": len(s),
                     "窗口内有效观测": n_win, "短历史": n_win < res.cfg["window"]})
    return pd.DataFrame(rows)
