"""factor_score.py 的单元测试：只用合成数据，不联网、不读本地行情。

运行：  python -m pytest test_factor_score.py -q
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import factor_score as fs

CFG = dict(window=120, min_periods=60)          # 测试里用短窗口，跑得快；默认参数另有专门的用例
N = 420
CAL = pd.bdate_range("2023-01-02", periods=N)


def _walk(seed, n=N, drift=0.0, sd=1.0, cal=CAL):
    r = np.random.default_rng(seed)
    return pd.Series(np.cumsum(r.normal(drift, sd, n)), index=cal[:n])


def _inputs(seed=0, cal=CAL):
    """七个因子，每个两个状态序列；f1 用"低端拥挤"、f4 用"高端拥挤"。"""
    out = {}
    for i, f in enumerate(fs.FACTORS):
        crowd = "lower" if f == "f1" else "upper" if f == "f4" else None
        out[f] = [fs.Component(f"{f}_a", _walk(seed * 100 + i * 2, cal=cal), w=0.5, crowd=crowd),
                  fs.Component(f"{f}_b", _walk(seed * 100 + i * 2 + 1, cal=cal), w=0.5)]
    return out


def _cut(inputs, cutoff):
    return {f: [replace(c, s=c.s[c.s.index <= cutoff], show=None) for c in comps] for f, comps in inputs.items()}


def _bump_future(inputs, cutoff, amount=500.0):
    """把 cutoff 之后的所有数据大幅改掉：过去的结果不应有任何变化。"""
    out = {}
    for f, comps in inputs.items():
        new = []
        for c in comps:
            s = c.s.copy()
            s[s.index > cutoff] = s[s.index > cutoff] * -3.0 + amount
            new.append(replace(c, s=s, show=None))
        out[f] = new
    return out


# ───────────── 百分位与水平分 ─────────────
def test_pct_rank_monotone_and_min_periods():
    up = fs.pct_rank(pd.Series(np.arange(10.0)), window=5, min_periods=3)
    assert up.iloc[:2].isna().all()
    assert (up.iloc[2:] == 1.0).all()                                  # 严格递增：当前值永远是窗口最大
    down = fs.pct_rank(pd.Series(np.arange(10.0)[::-1].copy()), window=5, min_periods=3)
    assert down.iloc[2] == pytest.approx(1 / 3)
    np.testing.assert_allclose(down.iloc[4:].to_numpy(), 1 / 5)         # 窗口 5：当前值永远最小


def test_pct_rank_ignores_missing_values():
    p = fs.pct_rank(pd.Series([1.0, 2.0, np.nan, 4.0, 5.0]), window=5, min_periods=3)
    assert np.isnan(p.iloc[2])                                         # 当前值为空 → 没有名次
    assert p.iloc[3] == 1.0 and p.iloc[4] == 1.0


def test_level_mapping_plain_and_crowded():
    p = pd.Series([0.0, 0.2, 0.5, 0.8, 0.9, 1.0, np.nan])
    plain = fs.level_from_pct(p)
    up = fs.level_from_pct(p, "upper")
    lo = fs.level_from_pct(p, "lower")
    np.testing.assert_allclose(plain.iloc[:6], [-1, -0.6, 0, 0.6, 0.8, 1.0], atol=1e-12)
    np.testing.assert_allclose(up.iloc[:6], [-1, -0.6, 0, 0.6, 0.0, -0.6], atol=1e-12)    # 80% 起回落，90% 归零，100% = -0.6
    np.testing.assert_allclose(lo.iloc[:6], [0.6, -0.6, 0, 0.6, 0.8, 1.0], atol=1e-12)    # 镜像
    assert np.isnan(plain.iloc[6]) and np.isnan(up.iloc[6]) and np.isnan(lo.iloc[6])


def test_level_mapping_is_continuous_at_the_crowding_start():
    eps = 1e-9
    a = fs.level_from_pct(pd.Series([0.8, 0.8 + eps]), "upper")
    assert abs(a.iloc[0] - a.iloc[1]) < 1e-6
    b = fs.level_from_pct(pd.Series([0.2, 0.2 - eps]), "lower")
    assert abs(b.iloc[0] - b.iloc[1]) < 1e-6


def test_wavg_renormalises_over_available_weights():
    a = pd.Series([1.0, np.nan, 1.0, np.nan])
    b = pd.Series([3.0, 3.0, np.nan, np.nan])
    out = fs._wavg([a, b], [0.5, 0.5])
    np.testing.assert_allclose(out.iloc[:3], [2.0, 3.0, 1.0])
    assert np.isnan(out.iloc[3])
    out = fs._wavg([a, b], [0.2, 0.8], min_share=0.5)
    assert out.iloc[0] == pytest.approx(2.6)
    assert out.iloc[1] == pytest.approx(3.0)                           # b 占 80%，够
    assert np.isnan(out.iloc[2])                                       # 只有 a（20%）：不够 50%
    assert np.isnan(out.iloc[3])


def test_component_level_and_momentum_follow_the_data():
    r = np.random.default_rng(5)
    base = pd.Series(r.normal(0, 0.1, 300), index=pd.bdate_range("2023-01-02", periods=300))
    up = base.copy()
    up.iloc[-8:] += np.arange(1, 9) * 0.3                              # 最后 8 天加速上行
    dn = base.copy()
    dn.iloc[-8:] -= np.arange(1, 9) * 0.3
    cfg = fs.settings(CFG)
    e_up = fs.eval_component(fs.Component("x", up), cfg)
    e_dn = fs.eval_component(fs.Component("x", dn), cfg)
    assert e_up["p"].iloc[-1] > 0.95 and e_up["lvl"].iloc[-1] > 0.9
    assert e_dn["p"].iloc[-1] < 0.05 and e_dn["lvl"].iloc[-1] < -0.9
    for h in ("short", "mid"):
        assert e_up["mom"][h].iloc[-1] > 0.8
        assert e_dn["mom"][h].iloc[-1] < -0.8


def test_component_ignores_duplicates_and_infinities():
    s = _walk(1).iloc[:200]
    dirty = pd.concat([s, s.iloc[-3:]])                                # 重复日期
    dirty.iloc[10] = np.inf
    e = fs.eval_component(fs.Component("x", dirty), fs.settings(CFG))
    assert e["s"].index.is_unique and np.isfinite(e["s"].dropna()).all()


def test_factor_score_is_level_share_blend():
    inputs = {"f5": [fs.Component("x", _walk(7))]}
    res = fs.score_index(inputs, CAL, CFG)
    share = res.cfg["level_share"]["f5"]
    for h in ("short", "mid"):
        expect = share * res.level["f5"] + (1 - share) * res.mom[h]["f5"]
        pd.testing.assert_series_equal(res.raw_scores[h]["f5"], expect, check_names=False)


def test_crowding_rule_flows_through_the_pipeline():
    n = 300
    rising = pd.Series(np.arange(n, dtype=float), index=CAL[:n])       # 永远是新高 → 百分位 100%
    inputs = {"f4": [fs.Component("rz", rising, crowd="upper")],
              "f1": [fs.Component("rel", -rising, crowd="lower")]}
    res = fs.score_index(inputs, CAL[:n], CFG)
    win = res.cfg["window"]
    assert res.level["f4"].iloc[-1] == pytest.approx(-0.6)             # 融资买入占比创新高：水平分不是 +1，而是 -0.6
    expect_f1 = fs.level_from_pct(pd.Series([1.0 / win]), "lower").iloc[0]
    assert res.level["f1"].iloc[-1] == pytest.approx(expect_f1)        # 防御相对强弱极低、拥挤：水平分被抬回
    assert res.flags["f4_crowd"].iloc[-1] and res.flags["f1_crowd"].iloc[-1]
    assert not res.flags["f4_crowd"].iloc[:50].any()                   # 历史不足时不报
    assert not res.flags["etf_extreme"].any()


# ───────────── 没有未来函数 ─────────────
@pytest.mark.parametrize("lag_t1", [False, True])
def test_no_look_ahead_truncation_and_perturbation(lag_t1):
    inputs = _inputs(seed=3)
    ext = pd.Series(np.random.default_rng(9).random(N) < 0.03, index=CAL)
    full = fs.score_index(inputs, CAL, CFG, lag_t1=lag_t1, etf_extreme=ext)
    cutoff = CAL[-70]
    for variant in (_cut(inputs, cutoff), _bump_future(inputs, cutoff)):
        cal2 = CAL if variant is not None and len(variant["f1"][0].s) == N else CAL[CAL <= cutoff]
        other = fs.score_index(variant, cal2, CFG, lag_t1=lag_t1, etf_extreme=ext.reindex(cal2))
        for h in full.frame:
            for name in ("frame", "scores", "raw_scores", "contrib", "mom"):
                a, b = getattr(full, name)[h], getattr(other, name)[h]
                pd.testing.assert_frame_equal(a.loc[:cutoff], b.loc[:cutoff], check_exact=False, rtol=1e-9, atol=1e-9)
            ag_a, ag_b = full.agreement(h), other.agreement(h)
            pd.testing.assert_series_equal(ag_a.loc[:cutoff], ag_b.loc[:cutoff], check_exact=False, rtol=1e-9, atol=1e-9)
        pd.testing.assert_frame_equal(full.level.loc[:cutoff], other.level.loc[:cutoff], check_exact=False, atol=1e-9)
        pd.testing.assert_frame_equal(full.flags.loc[:cutoff], other.flags.loc[:cutoff])


def test_future_changes_do_move_the_future():
    """反向检查：上面的测试不是因为"什么都没变"才通过。"""
    inputs = _inputs(seed=3)
    cutoff = CAL[-70]
    a = fs.score_index(inputs, CAL, CFG)
    b = fs.score_index(_bump_future(inputs, cutoff), CAL, CFG)
    assert not np.allclose(a.frame["short"]["raw"].loc[cutoff:].dropna().to_numpy(),
                           b.frame["short"]["raw"].loc[cutoff:].dropna().to_numpy())


# ───────────── 综合分 ─────────────
def test_composite_matrix_availability_rule():
    vals = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    ok = np.array([[True, True, True], [True, True, False], [True, False, False], [False, False, False]])
    W = np.array([[0.4, 0.3, 0.3]])
    comp, raw, den = fs.composite_matrix(vals, ok, W, min_share=0.7, span=3)
    np.testing.assert_allclose(den[:, 0], [1.0, 0.7, 0.4, 0.0])
    assert raw[0, 0] == pytest.approx(100.0)
    assert raw[1, 0] == pytest.approx(100.0)                           # 只有 70% 权重有数据：按有数据的部分重新归一
    assert np.isnan(raw[2, 0]) and np.isnan(raw[3, 0])                 # 40% / 0%：不够，记空
    assert np.isnan(comp[2, 0]) and np.isnan(comp[3, 0])


def test_composite_is_smoothed_not_single_day():
    n = 3
    vals = np.zeros((30, n))
    vals[10:] = 1.0                                                    # 第 10 天起所有因子 +1
    ok = np.ones((30, n), bool)
    W = np.full((1, n), 1 / 3)
    comp, raw, _ = fs.composite_matrix(vals, ok, W, 0.7, span=3)
    assert raw[10, 0] == pytest.approx(100.0)
    assert comp[10, 0] == pytest.approx(50.0)                          # span=3 → α=0.5：第一天只走一半
    assert comp[11, 0] == pytest.approx(75.0)
    assert comp[-1, 0] == pytest.approx(100.0, abs=0.01)


def test_ema_continues_across_a_gap_and_stays_causal():
    vals = np.ones((12, 2))
    ok = np.ones((12, 2), bool)
    ok[5:7] = False
    W = np.array([[0.5, 0.5]])
    comp, raw, _ = fs.composite_matrix(vals, ok, W, 0.7, span=3)
    assert np.isnan(comp[5, 0]) and np.isnan(comp[6, 0])
    assert comp[7, 0] == pytest.approx(100.0)
    assert comp[0, 0] == pytest.approx(100.0)


def test_sse50_skips_f1_f6_and_renormalises_weights():
    res = fs.score_index(_inputs(1), CAL, CFG, skip=fs.SSE50_SKIP)
    assert res.applicable == ["f2", "f3", "f4", "f5", "f7"]
    assert list(res.scores["short"].columns) == res.applicable
    for h in ("short", "mid"):
        assert res.weights[h].sum() == pytest.approx(1.0)
        base = res.cfg["weights"][h]
        total = sum(base[f] for f in res.applicable)
        for f in res.applicable:
            assert res.weights[h][f] == pytest.approx(base[f] / total)
    full = fs.score_index(_inputs(1), CAL, CFG)
    assert full.applicable == list(fs.FACTORS)


def test_composite_with_all_factors_equal_is_100_times_that_score():
    """七个因子都给同一条线（权重不影响结果）：综合分应是该因子分 ×100（未平滑的 raw）。"""
    s = _walk(11)
    inputs = {f: [fs.Component("x", s)] for f in fs.FACTORS}
    res = fs.score_index(inputs, CAL, dict(CFG, equalize=False))
    for h in ("short", "mid"):
        per = {f: res.cfg["level_share"][f] * res.level[f] + (1 - res.cfg["level_share"][f]) * res.mom[h][f] for f in fs.FACTORS}
        expect = sum(res.weights[h][f] * per[f] for f in fs.FACTORS) * 100.0
        pd.testing.assert_series_equal(res.frame[h]["raw"], expect, check_names=False, check_exact=False, atol=1e-9)


def test_contributions_add_up_to_the_raw_composite():
    res = fs.score_index(_inputs(2), CAL, CFG)
    for h in ("short", "mid"):
        tot = res.contrib[h].sum(axis=1, min_count=1)
        raw = res.frame[h]["raw"]
        both = raw.notna()
        assert both.sum() > 100
        np.testing.assert_allclose(tot[both].to_numpy(), raw[both].to_numpy(), atol=1e-9)
        assert res.contrib[h][~both].isna().all().all()


def test_missing_factor_data_is_tolerated():
    inputs = _inputs(4)
    inputs["f6"] = []                                                  # 跨境数据缺失
    inputs.pop("f7")
    res = fs.score_index(inputs, CAL, CFG)
    assert res.scores["short"]["f6"].isna().all() and res.scores["short"]["f7"].isna().all()
    last = res.frame["short"].iloc[-1]
    assert last["avail"] == pytest.approx(1 - res.weights["short"][["f6", "f7"]].sum())
    assert np.isfinite(last["composite"])                              # 缺 15%：仍有 85% > 70%
    for f in ("f3", "f4", "f5"):
        inputs[f] = []                                                 # 再缺三个：只剩 ①②，不够 70%
    res = fs.score_index(inputs, CAL, CFG)
    assert res.frame["short"]["composite"].isna().all()
    assert res.frame["short"]["state"].isna().all()


def test_empty_and_short_inputs_do_not_crash():
    res = fs.score_index({}, CAL, CFG)
    assert res.frame["short"]["composite"].isna().all()
    short = {f: [fs.Component("x", _walk(i).iloc[:40])] for i, f in enumerate(fs.FACTORS)}
    res = fs.score_index(short, CAL, CFG)                              # 40 天 < min_periods
    assert res.frame["mid"]["composite"].isna().all()
    assert res.latest("short")["avail"] == 0
    hs = fs.history_summary(res, "short")
    assert hs["首个有分日"].isna().all() and hs["短历史"].all()


def test_default_settings_run_on_realistic_length():
    res = fs.score_index(_inputs(6), CAL)                              # 不覆盖任何参数：window=250, min_periods=120
    assert res.cfg["window"] == 250
    f = res.frame["short"]["composite"].dropna()
    assert len(f) > 100 and f.abs().max() <= 100.0
    assert f.index[0] >= CAL[119]


def test_latest_and_five_day_change():
    res = fs.score_index(_inputs(2), CAL, CFG)
    lt = res.latest("short")
    f = res.frame["short"]["composite"]
    assert lt["date"] == CAL[-1]
    assert lt["change5"] == pytest.approx(f.iloc[-1] - f.iloc[-6])
    lt2 = res.latest("short", asof=CAL[-20])
    assert lt2["date"] == CAL[-20] and lt2["composite"] == pytest.approx(f.iloc[-20])
    assert res.latest("short", asof=CAL[0]) == {} or np.isnan(res.latest("short", asof=CAL[0])["composite"])


# ───────────── 偏多 / 偏空状态机 ─────────────
def _states(x, enter=25, exit_=10, days=3):
    st, up, dn = fs.states_matrix(np.asarray(x, float)[:, None], enter, exit_, days)
    return st[:, 0], up[:, 0], dn[:, 0]


def test_state_needs_three_consecutive_days_and_has_hysteresis():
    st, up, _ = _states([0, 30, 30, 30, 20, 12, 9, 0])
    np.testing.assert_array_equal(st, [0, 0, 0, 1, 1, 1, 0, 0])        # 第 3 天确认；20、12 仍在 +10 之上，保持；9 才解除
    np.testing.assert_array_equal(up, [0, 1, 2, 3, 0, 0, 0, 0])


def test_state_bearish_is_the_mirror_image():
    x = np.array([0, 30, 30, 30, 20, 12, 9, 0], float)
    bull, _, _ = _states(x)
    bear, _, dn = _states(-x)
    np.testing.assert_array_equal(bear, -bull)
    np.testing.assert_array_equal(dn, [0, 1, 2, 3, 0, 0, 0, 0])


def test_two_days_is_not_enough_and_a_dip_resets_the_count():
    st, _, _ = _states([30, 30, 0, 30, 30, 5])
    assert (st == 0).all()
    st, _, _ = _states([30, 30, 24, 30, 30, 30])
    np.testing.assert_array_equal(st, [0, 0, 0, 0, 0, 1])              # 24 < 25 打断连续；重新数


def test_missing_values_reset_the_state_machine():
    st, _, _ = _states([30, 30, 30, np.nan, 30, 30, 30])
    assert st[2] == 1 and np.isnan(st[3])
    np.testing.assert_array_equal(st[4:6], [0, 0])                     # 空值后要重新连续 3 天
    assert st[6] == 1


def test_a_direct_flip_needs_its_own_three_days():
    st, _, _ = _states([30, 30, 30, -30, -30, -30, -30])
    np.testing.assert_array_equal(st, [0, 0, 1, 0, 0, -1, -1])         # 偏多 → 先回中性（< +10）→ 再连续 3 天才偏空


def test_state_columns_are_independent():
    X = np.column_stack([[30, 30, 30, 30], [-30, -30, -30, -30], [0, 0, 0, 0]]).astype(float)
    st, _, _ = fs.states_matrix(X, 25, 10, 3)
    np.testing.assert_array_equal(st[-1], [1, -1, 0])


# ───────────── 权重敏感度 ─────────────
def test_sample_weights_respect_sum_bounds_and_seed():
    W = fs.sample_weights(7, 200, 0.05, 0.30, np.random.default_rng(0))
    assert W.shape == (200, 7)
    np.testing.assert_allclose(W.sum(axis=1), 1.0)
    assert W.min() >= 0.05 - 1e-12 and W.max() <= 0.30 + 1e-12
    np.testing.assert_array_equal(W, fs.sample_weights(7, 200, 0.05, 0.30, np.random.default_rng(0)))
    W5 = fs.sample_weights(5, 100, 0.05, 0.30, np.random.default_rng(1))   # 上证50 只有 5 个因子，也要抽得出来
    assert W5.shape == (100, 5)
    np.testing.assert_allclose(W5.sum(axis=1), 1.0)
    assert W5.max() <= 0.30 + 1e-12 and W5.min() >= 0.05 - 1e-12


def test_agreement_is_one_when_every_factor_agrees():
    cfg = fs.settings()
    idx = pd.bdate_range("2024-01-01", periods=60)
    scores = pd.DataFrame(0.9, index=idx, columns=list(fs.FACTORS))
    base = pd.Series(cfg["weights"]["short"])
    a = fs.agreement(scores, base, cfg)
    assert (a == 1.0).all()


def test_agreement_is_low_when_the_factors_split_the_vote():
    cfg = fs.settings()
    idx = pd.bdate_range("2024-01-01", periods=60)
    base = pd.Series(cfg["weights"]["short"])
    pos = ["f1", "f2", "f3"]                                           # 默认权重：多空两边各 50% → 综合分恰为 0
    scores = pd.DataFrame({f: (1.0 if f in pos else -1.0) for f in fs.FACTORS}, index=idx)
    assert base[pos].sum() == pytest.approx(0.5)
    a = fs.agreement(scores, base, cfg)
    assert 0.3 < a.iloc[-1] < 0.95                                     # 换一组权重，结论经常变


def test_agreement_with_identical_weight_sets_is_one(monkeypatch):
    cfg = fs.settings()
    idx = pd.bdate_range("2024-01-01", periods=60)
    base = pd.Series(cfg["weights"]["short"])
    scores = pd.DataFrame({f: (1.0 if i % 2 else -1.0) for i, f in enumerate(fs.FACTORS)}, index=idx)
    monkeypatch.setattr(fs, "sample_weights", lambda n, k, lo, hi, rng: np.tile(base.to_numpy()[None, :], (k, 1)))
    assert (fs.agreement(scores, base, cfg) == 1.0).all()


def test_agreement_n_days_returns_the_tail_only():
    res = fs.score_index(_inputs(8), CAL, CFG)
    full = res.agreement("short")
    tail = res.agreement("short", n_days=40)
    assert len(tail) == 40 and tail.index.equals(full.index[-40:])
    assert tail.dropna().between(0, 1).all()


def test_agreement_is_deterministic():
    res = fs.score_index(_inputs(8), CAL, CFG)
    pd.testing.assert_series_equal(res.agreement("mid", 30), res.agreement("mid", 30))


# ───────────── 波动均衡 ─────────────
def test_equalize_pulls_factor_volatilities_together_and_is_causal():
    r = np.random.default_rng(3)
    idx = pd.bdate_range("2022-01-03", periods=400)
    df = pd.DataFrame({"a": r.normal(0, 0.10, 400), "b": r.normal(0, 0.14, 400)}, index=idx)
    out = fs.equalize(df, window=250, min_periods=60)
    pd.testing.assert_frame_equal(out.iloc[:59], df.iloc[:59])         # 历史不够：不调整
    before = np.log(df["b"].rolling(250).std() / df["a"].rolling(250).std()).iloc[-1]
    after = np.log(out["b"].rolling(250).std() / out["a"].rolling(250).std()).iloc[-1]
    assert abs(after) < abs(before) * 0.5
    cut = fs.equalize(df.iloc[:300], window=250, min_periods=60)
    pd.testing.assert_frame_equal(out.iloc[:300], cut)


def test_equalize_multiplier_is_clipped():
    r = np.random.default_rng(4)
    idx = pd.bdate_range("2022-01-03", periods=300)
    df = pd.DataFrame({"a": r.normal(0, 0.02, 300), "b": r.normal(0, 0.5, 300)}, index=idx)
    out = fs.equalize(df, window=250, min_periods=60)
    ratio_a = (out["a"] / df["a"]).iloc[100:].abs()
    assert ratio_a.max() == pytest.approx(1.35) and ratio_a.min() == pytest.approx(1.35)
    small = df["b"].abs() < 0.5
    ratio_b = (out["b"] / df["b"])[small].iloc[60:]
    assert ratio_b.max() == pytest.approx(0.75) and ratio_b.min() == pytest.approx(0.75)
    assert out.abs().max().max() <= 1.0


# ───────────── ② 的政策资金事件、T+1 滞后 ─────────────
def test_etf_extreme_days_zero_out_factor_two():
    inputs = _inputs(5)
    ext = pd.Series(False, index=CAL)
    ext.iloc[-12:-7] = True
    base = fs.score_index(inputs, CAL, CFG)
    res = fs.score_index(inputs, CAL, CFG, etf_extreme=ext)
    for h in ("short", "mid"):
        assert (res.scores[h]["f2"].iloc[-12:-7] == 0).all()
        assert (base.scores[h]["f2"].iloc[-12:-7] != 0).any()
        pd.testing.assert_series_equal(res.scores[h]["f3"], base.scores[h]["f3"])
        assert not np.allclose(res.frame[h]["raw"].iloc[-12:-7], base.frame[h]["raw"].iloc[-12:-7])
        np.testing.assert_allclose(res.contrib[h]["f2"].iloc[-12:-7].to_numpy(), 0.0, atol=1e-12)
    assert res.flags["etf_extreme"].iloc[-12:-7].all() and res.flags["etf_extreme"].sum() == 5
    lag = fs.score_index(inputs, CAL, CFG, lag_t1=True, etf_extreme=ext)
    assert lag.flags["etf_extreme"].iloc[-11:-6].all() and lag.flags["etf_extreme"].sum() == 5   # 滞后一天披露


def test_strict_mode_lags_only_the_late_published_factors():
    inputs = _inputs(5)
    live = fs.score_index(inputs, CAL, CFG)
    strict = fs.score_index(inputs, CAL, CFG, lag_t1=True)
    for h in ("short", "mid"):
        for f in fs.FACTORS:
            a, b = strict.raw_scores[h][f], live.raw_scores[h][f]
            if f in fs.LAG_T1:
                pd.testing.assert_series_equal(a, b.shift(fs.LAG_T1[f]))
            else:
                pd.testing.assert_series_equal(a, b)


def test_live_mode_fills_a_single_missing_day_but_not_two():
    s = _walk(2)
    s2 = s.copy()
    s2.iloc[-1] = np.nan                                               # 今天的 ETF 份额还没出来
    r1 = fs.score_index({"f2": [fs.Component("x", s2)]}, CAL, CFG)
    assert np.isfinite(r1.scores["short"]["f2"].iloc[-1])              # 沿用昨天
    s3 = s.copy()
    s3.iloc[-2:] = np.nan
    r2 = fs.score_index({"f2": [fs.Component("x", s3)]}, CAL, CFG)
    assert np.isnan(r2.scores["short"]["f2"].iloc[-1])                 # 连缺两天：不再沿用


# ───────────── 其他 ─────────────
def test_history_summary_flags_short_history():
    res = fs.score_index(_inputs(1), CAL, CFG)
    hs = fs.history_summary(res, "short")
    assert list(hs["因子"]) == [fs.NAMES[f] for f in fs.FACTORS]
    assert (hs["有分天数"] > 100).all()
    assert (hs["首个有分日"] > CAL[0].date()).all()
    full = fs.score_index(_inputs(1), CAL, dict(CFG, window=500, min_periods=60))
    assert fs.history_summary(full, "short")["短历史"].all()           # 窗口 500 天，只有 420 天数据


def test_settings_merge_does_not_mutate_the_config():
    import config
    before = dict(config.SCORE)
    s = fs.settings({"window": 99})
    assert s["window"] == 99 and config.SCORE["window"] == before["window"]
    assert fs.settings()["window"] == before["window"]


def test_config_weights_are_consistent():
    cfg = fs.settings()
    for h in cfg["horizons"]:
        w = cfg["weights"][h]
        assert set(w) == set(fs.FACTORS) and sum(w.values()) == pytest.approx(1.0)
        assert all(cfg["sens_bounds"][0] <= v <= cfg["sens_bounds"][1] for v in w.values())
    assert set(cfg["level_share"]) == set(fs.FACTORS)
    assert all(0 <= v <= 1 for v in cfg["level_share"].values())
    assert cfg["exit"] < cfg["enter"] and cfg["mom_blend"][0] + cfg["mom_blend"][1] == pytest.approx(1.0)
