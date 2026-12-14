"""score_eval.py 的单元测试：用手算的小例子和"人为造出的有 / 没有预测力"的数据验证口径。

运行：  python -m pytest test_score_eval.py -q
"""
import numpy as np
import pandas as pd
import pytest

import factor_score as fs
import score_eval as ev
import score_inputs as si
from test_score_inputs import CAL, N, full_D


def _idx(n):
    return pd.bdate_range("2023-01-02", periods=n)


# ───────────── 前瞻收益的口径 ─────────────
def test_forward_returns_by_hand():
    px = pd.Series([100.0, 101, 102, 103, 104, 105], index=_idx(6))
    f = ev.forward_returns(px, 2, entry_lag=1)                      # t 日信号：t+1 收盘入场，持有 2 天 → 到 t+3 收盘
    assert f.iloc[0] == pytest.approx(103 / 101 - 1)
    assert f.iloc[1] == pytest.approx(104 / 102 - 1)
    assert f.iloc[2] == pytest.approx(105 / 103 - 1)
    assert f.iloc[3:].isna().all()
    g = ev.forward_returns(px, 2, entry_lag=0)                      # 当日收盘入场
    assert g.iloc[0] == pytest.approx(102 / 100 - 1) and g.iloc[-2:].isna().all() and g.iloc[:4].notna().all()


def test_forward_returns_ignores_gaps_and_unsorted_input():
    px = pd.Series([100.0, np.nan, 102, 103], index=_idx(4))
    f = ev.forward_returns(px.iloc[::-1], 1, entry_lag=1)           # 乱序、有空值：先排序、去空再算
    assert f.index.is_monotonic_increasing and len(f) == 3
    assert f.iloc[0] == pytest.approx(103 / 102 - 1)


def test_entry_lag_decides_which_days_are_rewarded():
    """t 日的信号只预测 t+1 当天的收益：当日收盘入场能抓到，次日收盘入场就抓不到。"""
    r = np.random.default_rng(0)
    n = 800
    x = pd.Series(r.normal(size=n), index=_idx(n))
    ret = (0.5 * x.shift(1).fillna(0) + r.normal(0, 0.5, n)) * 0.01          # r_{t+1} = 0.5 * x_t + 噪声
    px = pd.Series(100 * np.exp(np.cumsum(ret.to_numpy())), index=x.index)
    now = ev.rank_ic(x, ev.forward_returns(px, 1, entry_lag=0), h=1)
    nxt = ev.rank_ic(x, ev.forward_returns(px, 1, entry_lag=1), h=1)
    assert now["ic"] > 0.3 and now["sig"]
    assert abs(nxt["ic"]) < 0.12 and not nxt["sig"]


# ───────────── IC、稳定性 ─────────────
def test_rank_ic_basic_cases():
    x = pd.Series(np.arange(200.0))
    assert ev.rank_ic(x, x * 3 + 1)["ic"] == pytest.approx(1.0)
    assert ev.rank_ic(x, -x)["ic"] == pytest.approx(-1.0)
    assert ev.rank_ic(x.iloc[:30], x.iloc[:30])["ic"] != ev.rank_ic(x.iloc[:30], x.iloc[:30])["ic"]       # 样本 < 60：不给
    assert np.isnan(ev.rank_ic(pd.Series(1.0, index=x.index), x)["ic"])                                     # 一条常数线：不给


def test_rank_ic_standard_error_uses_overlap_adjusted_sample_size():
    x = pd.Series(np.arange(500.0))
    a, b = ev.rank_ic(x, x, h=1), ev.rank_ic(x, x, h=10)
    assert a["n_eff"] == 500 and b["n_eff"] == 50
    assert a["se"] == pytest.approx(1 / np.sqrt(500)) and b["se"] == pytest.approx(1 / np.sqrt(50))


def test_random_signals_are_rarely_significant():
    r = np.random.default_rng(1)
    hits = 0
    for _ in range(100):
        x, y = pd.Series(r.normal(size=600)), pd.Series(r.normal(size=600))
        hits += ev.rank_ic(x, y, h=1)["sig"]
    assert hits <= 12                                                # 名义 5%：留足余量


def test_block_ics_and_stability_labels():
    r = np.random.default_rng(2)
    x = pd.Series(r.normal(size=900))
    good = x + r.normal(0, 0.5, 900)
    ics = ev.block_ics(x, good, 3)
    assert len(ics) == 3 and all(v > 0.5 for v in ics)
    assert ev.stability(ics, ev.rank_ic(x, good)["ic"]) == "稳定"
    flip = good.copy()
    flip.iloc[600:] = -flip.iloc[600:]                              # 最后 1/3 方向反了
    ics2 = ev.block_ics(x, flip, 3)
    assert ics2[0] > 0 and ics2[1] > 0 and ics2[2] < 0
    assert ev.stability(ics2, ev.rank_ic(x, flip)["ic"]) == "1段反向"
    flip2 = good.copy()
    flip2.iloc[300:] = -flip2.iloc[300:]
    ics3 = ev.block_ics(x, flip2, 3)
    assert ev.stability(ics3, 0.2) == "多段反向"
    assert ev.stability([np.nan, np.nan], 0.2) == "无法判断" and ev.stability(ics, np.nan) == "无法判断"
    assert all(v != v for v in ev.block_ics(x.iloc[:50], good.iloc[:50], 3, min_n=30))                     # 每段不足 30 个：不给


def test_quantile_spread():
    r = np.random.default_rng(3)
    x = pd.Series(r.normal(size=1000))
    y = 0.01 * x + pd.Series(r.normal(0, 0.01, 1000))
    q = ev.quantile_spread(x, y, 5)
    assert q["spread"] > 0 and q["top"] > q["bottom"] and len(q["means"]) == 5
    assert q["means"] == sorted(q["means"])                         # 信号越强收益越高：单调
    assert ev.quantile_spread(x.iloc[:50], y.iloc[:50])["spread"] != ev.quantile_spread(x.iloc[:50], y.iloc[:50])["spread"]


# ───────────── 状态分组、稳定性 ─────────────
def test_bucket_stats_by_hand():
    idx = _idx(8)
    state = pd.Series([1, 1, 0, 0, -1, -1, np.nan, 1], index=idx)
    fwd = pd.Series([0.02, 0.04, 0.00, -0.02, -0.03, -0.01, 0.5, np.nan], index=idx)
    t = ev.bucket_stats(state, {5: fwd}).set_index("状态")
    assert t.loc["偏多", "天数"] == 3 and t.loc["偏多", "后5日均值"] == pytest.approx(0.03)        # 最后一个偏多日没有收益：不计入均值
    assert t.loc["偏多", "后5日上涨占比"] == 1.0
    assert t.loc["偏空", "后5日均值"] == pytest.approx(-0.02) and t.loc["偏空", "后5日上涨占比"] == 0.0
    assert t.loc["中性", "后5日均值"] == pytest.approx(-0.01)
    assert t.loc["中性", "后5日上涨占比"] == 0.0                       # 收益恰好为 0 的那天不算"上涨"
    assert t.loc["全部", "天数"] == 7                                # 状态为空的那天不算
    assert t.loc["偏多", "占比"] == pytest.approx(3 / 7)


def test_run_stats():
    s = pd.Series([0, 0, 1, 1, 1, 0, -1, -1, 0, np.nan])
    r = ev.run_stats(s)
    assert r["changes"] == 4 and r["days"] == 9
    assert r["avg_run_bull"] == 3 and r["avg_run_bear"] == 2
    assert r["share_bull"] == pytest.approx(3 / 9) and r["share_bear"] == pytest.approx(2 / 9)
    assert r["changes_per_year"] == pytest.approx(4 / 9 * 250)
    assert ev.run_stats(pd.Series([1.0])) == {}
    assert np.isnan(ev.run_stats(pd.Series([0.0, 0, 0]))["avg_run_bull"])


# ───────────── 整套检验 ─────────────
def _scored(seed=1):
    D = full_D(seed)
    return D, si.score_all(D, lag_t1=True)


def test_evaluate_index_structure_and_random_data_has_no_edge():
    D, res = _scored(1)
    r = res["沪深300"]
    px = D["idx_close"]["000300"]
    out = ev.evaluate_index(px, r, "short", old=pd.Series(np.sin(np.arange(N) / 7.0), index=CAL), equal=si.score_all(D, lag_t1=True, cfg=si.equal_weight_cfg())["沪深300"])
    assert out["hold"] == [5, 10] and set(out["factors"]) == set(fs.FACTORS)
    assert {"composite", "equal", "old", "buckets", "runs", "agreement_mean"} <= set(out)
    assert set(out["composite"]["ic"]) == {5, 10}
    assert out["weights"]["f3"] == pytest.approx(r.weights["short"]["f3"])
    b = out["buckets"].set_index("状态")
    assert b.loc["全部", "天数"] == r.frame["short"]["state"].notna().sum()
    assert 0 <= out["agreement_mean"] <= 1
    c = out["composite"]["ic"][5]
    assert c["n"] > 100 and abs(c["ic"]) < 0.35                      # 随机游走构造的数据：没有预测力
    for f, d in out["factors"].items():
        assert d["days"] > 100 and d["first"] is not None


def test_a_signal_with_real_predictive_power_is_detected_and_a_reversed_one_is_too():
    """评分算出来之后，再按"评分高 → 之后涨"造一条价格路径：检验要能认出正向（和反向）关系。"""
    D, res = _scored(2)
    r = res["沪深300"]
    comp = r.frame["short"]["composite"].fillna(0.0)
    noise = np.random.default_rng(5).normal(0, 0.004, N)
    for sign in (+1, -1):
        ret = sign * 0.0006 * comp.shift(2).fillna(0.0).to_numpy() / 10.0 + noise        # 信号日 t 之后（t+2 起）的收益与 comp_t 相关
        px = pd.Series(100 * np.exp(np.cumsum(ret)), index=CAL)
        out = ev.evaluate_index(px, r, "short")
        c = out["composite"]["ic"][5]
        assert np.sign(c["ic"]) == sign and abs(c["ic"]) > 0.2 and c["sig"]
        assert np.sign(out["composite"]["q"][5]["spread"]) == sign
        up = out["buckets"].set_index("状态")
        if up.loc["偏多", "天数"] > 20 and up.loc["偏空", "天数"] > 20:
            assert sign * (up.loc["偏多", "后5日均值"] - up.loc["偏空", "后5日均值"]) > 0


def test_veto_list_flags_only_factors_that_flip_in_two_or_more_periods():
    mk = lambda stab: {"ic": {5: {"ic": 0.1, "stab": stab}}}
    per = {"沪深300": {"short": {"hold": [5, 10], "blocks": 3, "factors": {"f1": mk("稳定"), "f2": mk("1段反向"), "f3": mk("多段反向")}}},
           "中证500": {"short": {"hold": [5, 10], "blocks": 3, "factors": {"f4": mk("多段反向")}}}}
    v = ev.veto_list(per, "short")
    assert [(a, b) for a, b, _ in v] == [("沪深300", "f3"), ("中证500", "f4")]
    assert "③" in v[0][2] and "多段反向" not in v[0][2] and "≥2 段" in v[0][2]
    assert ev.veto_list({"沪深300": {}}, "short") == []
