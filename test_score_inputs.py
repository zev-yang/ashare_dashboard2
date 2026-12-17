"""score_inputs.py 的单元测试：合成数据，不联网、不读本地行情。

每个因子的"方向"都用一段人为制造的单边行情验证：偏多的数据变化 → 动量分 > 0，偏空的变化 → 动量分 < 0。
运行：  python -m pytest test_score_inputs.py -q
"""
import numpy as np
import pandas as pd
import pytest

import analytics as an
import factor_score as fs
import score_inputs as si

N = 520
CAL = pd.bdate_range("2022-01-03", periods=N)
SHIFT = 25                                                    # 最后 25 个交易日出现单边变化
INDEXES = {"沪深300": dict(code="000300", fut="IF", mult=300), "上证50": dict(code="000016", fut="IH", mult=300)}
ETF_GROUPS = {"沪深300": ["510300"], "上证50": ["510050"]}


def _rng(seed):
    return np.random.default_rng(seed)


def ramp(sign=1.0, k=SHIFT, n=N):
    r = np.zeros(n)
    r[-k:] = np.linspace(1.0 / k, 1.0, k)
    return sign * r


def _px(seed, vol=0.008, drift=0.0002, extra=None, start=100.0):
    lp = np.cumsum(_rng(seed).normal(drift, vol, N)) + (0.0 if extra is None else extra)
    return pd.Series(start * np.exp(lp), index=CAL)


def base_D(seed=0, f5_sign=0.0):
    """只有指数日线（⑤ 均线用）。f5_sign：最后 25 天的单边行情（+1 上涨、-1 下跌）。"""
    ic = pd.DataFrame({"000300": _px(seed), "000016": _px(seed + 1, extra=ramp(f5_sign) * 0.15)})
    ic["000300"] = _px(seed, extra=ramp(f5_sign) * 0.15)
    return dict(indexes=INDEXES, bench="沪深300", idx_close=ic)


def with_f1(D, sign, seed=10):
    """sign=+1：防御篮子跑输（偏多）；-1：防御篮子跑赢（偏空）。"""
    sc = pd.DataFrame({c: _px(seed + i, vol=0.006, drift=0.0, extra=-ramp(sign) * 0.35) for i, c in enumerate(["601398", "601939", "601288"])})
    return dict(D, sec_close=sc, def_codes=list(sc.columns))


def with_f2(D, sign, seed=20, per_day=0.4, days=8):
    r = _rng(seed)
    f = pd.Series(r.normal(0, 0.15, N), index=CAL)
    f.iloc[-days:] += sign * per_day
    flow = pd.DataFrame({"510300": f, "510050": f * 0.5})
    aum = pd.DataFrame({"510300": 100.0 + r.normal(0, 0.5, N), "510050": 50.0 + r.normal(0, 0.3, N)}, index=CAL)
    return dict(D, flow=flow, aum=aum, etf_groups=ETF_GROUPS)


def _contract(d, variety="IF", min_days=10):
    y, m = d.year, d.month
    while True:
        if (pd.Timestamp(an.third_friday(y, m)) - d).days >= min_days:
            return f"{variety}{y % 100:02d}{m:02d}"
        m += 1
        if m > 12:
            y, m = y + 1, 1


def with_f3(D, sign, seed=30):
    r = _rng(seed)
    long_ = 100_000 + r.normal(0, 2_000, N) + ramp(sign) * 40_000
    short = 120_000 + r.normal(0, 2_000, N)
    tot = pd.DataFrame({"long": long_, "short": short}, index=CAL)
    tot["net"] = tot["long"] - tot["short"]
    px = D["idx_close"]["000300"]
    ann = -0.05 + r.normal(0, 0.01, N) + ramp(sign) * 0.15
    contracts = [_contract(d) for d in CAL]
    days = np.array([(pd.Timestamp(an.contract_expiry(c)) - d).days for c, d in zip(contracts, CAL)], float)
    basis = pd.DataFrame({"contract": contracts, "S": px.to_numpy(), "F": px.to_numpy() * (1 + ann * days / 365.0),
                          "scale_bad": False}, index=CAL)
    return dict(D, rank_tot={"沪深300": tot}, basis={"沪深300": basis}), ann, days


def with_f4(D, sign, seed=40):
    r = _rng(seed)
    ratio = 0.08 + r.normal(0, 0.004, N) + ramp(sign) * 0.06
    bal = 1000.0 * np.exp(np.cumsum(r.normal(0.0005, 0.003, N)) + ramp(sign) * 0.08)
    g = pd.DataFrame({"buy": ratio * 1000.0, "bal": bal, "ratio": ratio}, index=CAL)
    g["dbal"] = g["bal"].diff()
    return dict(D, mg={"沪深300": g, "上证50": g})


def with_f6(D, sign, seed=60):
    r = _rng(seed)
    cb = pd.DataFrame({
        "kweb_a50": 0.5 * np.exp(np.cumsum(r.normal(0, 0.01, N)) + ramp(sign) * 0.35),
        "hsahp": 130.0 * np.exp(np.cumsum(r.normal(0, 0.01, N)) - ramp(sign) * 0.20),
        "us10y": 4.0 + np.cumsum(r.normal(0, 0.02, N)) - ramp(sign) * 1.0,
        "cn10y": 2.5 + np.cumsum(r.normal(0, 0.01, N)) + ramp(sign) * 0.6,
        "fx": 7.0 + np.cumsum(r.normal(0, 0.005, N)),
    }, index=CAL)
    return dict(D, cb_series=cb)


def with_f7(D, sign, seed=70):
    """sign=+1：人民币升值（美元兑人民币下行，偏多）；-1：人民币贬值（偏空）。"""
    rate = 7.0 * np.exp(np.cumsum(_rng(seed).normal(0, 0.002, N)) - ramp(sign) * 0.09)
    return dict(D, fx_rate=pd.Series(rate, index=CAL))


def _res(D, nm="沪深300", **kw):
    return si.score_all(D, **kw)[nm]


def _last(res, f, h="short", what="mom"):
    obj = getattr(res, what)
    obj = obj[h] if isinstance(obj, dict) else obj
    return obj[f].iloc[-1]


# ───────────── 每个因子的方向 ─────────────
@pytest.mark.parametrize("builder,f,uses_tuple", [
    (with_f1, "f1", False), (with_f2, "f2", False), (with_f3, "f3", True), (with_f4, "f4", False),
    (with_f6, "f6", False), (with_f7, "f7", False)])
def test_bullish_data_changes_give_positive_momentum_and_bearish_ones_negative(builder, f, uses_tuple):
    for h in ("short", "mid"):
        up = builder(base_D(), +1)
        dn = builder(base_D(), -1)
        up, dn = (up[0], dn[0]) if uses_tuple else (up, dn)
        r_up, r_dn = _res(up), _res(dn)
        assert _last(r_up, f, h) > 0.5, (f, h, _last(r_up, f, h))
        assert _last(r_dn, f, h) < -0.5, (f, h, _last(r_dn, f, h))
        assert _last(r_up, f, h, "raw_scores") > _last(r_dn, f, h, "raw_scores")      # 总分的方向也一致


def test_f5_trend_direction():
    """匀速上涨 / 下跌时，"加速度"（动量）本来就接近 0，信号主要来自水平分；所以这里看水平分和两部分合成后的因子分。"""
    up, dn = _res(base_D(f5_sign=+1)), _res(base_D(f5_sign=-1))
    assert _last(up, "f5", what="level") > 0.8 and _last(dn, "f5", what="level") < -0.8
    for h in ("short", "mid"):
        assert _last(up, "f5", h, "raw_scores") > 0.4 and _last(dn, "f5", h, "raw_scores") < -0.4
    ma_gap = {p["name"]: p for p in up.parts["f5"]}["MA20相对MA60"]
    assert ma_gap["mom"]["short"].iloc[-1] > 0.5                 # MA20 相对 MA60 的差还在加大


def test_each_factor_reacts_to_its_own_data_only():
    """只动 ⑦ 的汇率：别的因子的得分一点不变。"""
    D0 = with_f6(with_f4(base_D(), 0), 0)
    a = _res(with_f7(D0, 0))
    b = _res(with_f7(D0, -1))
    for f in ("f4", "f5", "f6"):
        pd.testing.assert_series_equal(a.raw_scores["short"][f], b.raw_scores["short"][f])
    assert not np.allclose(a.raw_scores["short"]["f7"].dropna(), b.raw_scores["short"]["f7"].dropna())


def test_fx_column_inside_cross_border_is_not_double_counted():
    D = with_f6(base_D(), 0)
    D2 = dict(D, cb_series=D["cb_series"].assign(fx=D["cb_series"]["fx"] * 1.5 + 100.0))
    pd.testing.assert_frame_equal(_res(D).raw_scores["short"], _res(D2).raw_scores["short"])
    assert [c.name for c in si.f6_components(D)] == [s[3] for s in si.F6_SPEC]


# ───────────── ① ─────────────
def test_f1_is_negative_log_relative_strength_and_marked_crowd_lower():
    D = with_f1(base_D(), 0)
    (c,) = si.f1_components(D)
    assert c.crowd == "lower"
    np.testing.assert_allclose(c.s.to_numpy(), -np.log(c.show.to_numpy()))
    assert (c.show > 0).all()


def test_f1_needs_enough_history_and_data():
    D = with_f1(base_D(), 0)
    assert si.f1_components(dict(D, sec_close=D["sec_close"].iloc[:20], def_codes=D["def_codes"])) == []
    assert si.f1_components(dict(D, def_codes=[])) == []
    assert si.f1_components(dict(D, sec_close=None)) == []
    assert si.f1_components(dict(D, def_codes=["999999"])) == []


# ───────────── ② ─────────────
def test_f2_normalises_by_opening_aum_and_flags_policy_events():
    D = with_f2(base_D(), +1, per_day=1.2, days=8)                  # 1.2 亿/天 × 5 天 / 规模 100 亿 ≈ 6% → 极端
    comps, ext = si.f2_components(D, "沪深300")
    assert [c.name for c in comps] == ["5日净申购/规模", "20日净申购/规模"]
    n5 = comps[0].s
    manual = D["flow"]["510300"].rolling(5).sum() / D["aum"]["510300"].shift(5)
    np.testing.assert_allclose(n5.dropna().to_numpy(), manual.dropna().to_numpy(), rtol=1e-9)
    assert ext.iloc[-1] and not ext.iloc[:100].any()
    res = _res(D)
    assert res.flags["etf_extreme"].iloc[-1]
    assert res.scores["short"]["f2"].iloc[-1] == 0.0                # 极端日 ② 不当信号
    assert res.raw_scores["short"]["f2"].iloc[-1] > 0.5             # 未处理前其实是个很强的"流入"
    D2 = with_f2(base_D(), +1, per_day=0.4, days=8)                 # 约 2%：不到 3% 的极端线
    assert not _res(D2).flags["etf_extreme"].iloc[-1]


def test_f2_event_stays_flagged_while_it_is_inside_the_20_day_window():
    """5 日净申购只在事件发生后的 5 天里"极端"，但同一笔资金会留在 20 日净申购里近 20 天。
    只标 5 天的话，事件过去 6 天后 ② 又会按"普通大幅流入"满额计分（实盘截图里 20 日 +31%、5 日 -0.01% 就是这种状态）。"""
    D = with_f2(base_D(), 0)
    r = _rng(20)
    f = pd.Series(r.normal(0, 0.15, N), index=CAL)
    f.iloc[-40:-32] += 1.2                                          # 一波 8 天的大额流入，之后恢复平静
    D = dict(D, flow=pd.DataFrame({"510300": f, "510050": f * 0.5}))
    comps, ext = si.f2_components(D, "沪深300")
    n5, n20 = comps[0].s, comps[1].s
    last_hit = n5.index[(n5.abs() >= 0.03).to_numpy()][-1]
    pos = CAL.get_loc(last_hit)
    probe = pos + 8                                                  # 事件的 5 日窗口早已过去
    assert abs(n5.iloc[probe]) < 0.03 and n20.iloc[probe] > 0.03     # 5 日已经平静，20 日里还装着这笔资金
    assert ext.iloc[pos:pos + 20].all() and not ext.iloc[pos + 20]   # 标记持续 20 个交易日，第 21 天解除
    res = _res(D)
    assert res.flags["etf_extreme"].iloc[probe]
    assert res.scores["short"]["f2"].iloc[probe] == 0.0
    assert res.raw_scores["short"]["f2"].iloc[probe] != 0.0          # 不处理的话它会按普通信号计分
    old = _res(D, cfg={"etf_extreme_hold": 1})                       # 旧行为：只标 5 日窗口
    assert not old.flags["etf_extreme"].iloc[probe] and old.scores["short"]["f2"].iloc[probe] != 0.0


def test_f2_tolerates_one_missing_day_but_not_a_big_hole():
    D = with_f2(base_D(), 0)
    flow = D["flow"].copy()
    flow.iloc[-3, :] = np.nan                                        # 例如拆分日被剔除
    comps, _ = si.f2_components(dict(D, flow=flow), "沪深300")
    assert np.isfinite(comps[0].s.iloc[-1]) and np.isfinite(comps[1].s.iloc[-1])
    flow.iloc[-4:-1, :] = np.nan
    comps, _ = si.f2_components(dict(D, flow=flow), "沪深300")
    assert np.isnan(comps[0].s.iloc[-1])                             # 5 天里缺 3 天：不给


def test_f2_missing_data_returns_nothing():
    D = base_D()
    assert si.f2_components(D, "沪深300") == ([], None)
    assert si.f2_components(dict(D, flow=pd.DataFrame(), aum=pd.DataFrame(), etf_groups=ETF_GROUPS), "沪深300") == ([], None)
    D2 = with_f2(D, 0)
    assert si.f2_components(D2, "中证500") == ([], None)            # 没有这个组的 ETF


# ───────────── ③ ─────────────
def test_f3_basis_is_recomputed_with_min_days_and_clip():
    D, ann, days = with_f3(base_D(), 0)
    comps = si.f3_components(D, "沪深300")
    assert [c.name for c in comps] == ["前20席净持仓失衡度", "主力合约年化基差"]
    got = comps[1].s
    ok = days >= si.BASIS_MIN_DAYS
    np.testing.assert_allclose(got.to_numpy()[ok], np.clip(ann, -0.4, 0.4)[ok], atol=1e-9)
    # 交割周：选一个离当月合约到期只剩 1~6 天的日子，把它的价差改成离谱的 +50%
    near = [i for i in range(100, N - 5)
            if 1 <= (pd.Timestamp(an.contract_expiry(_contract(CAL[i], min_days=0))) - CAL[i]).days < si.BASIS_MIN_DAYS]
    assert near, "synthetic calendar has no expiry-week day"
    i = near[0]
    b = D["basis"]["沪深300"].copy()
    b.iloc[i, b.columns.get_loc("contract")] = _contract(CAL[i], min_days=0)
    b.iloc[i, b.columns.get_loc("F")] = b["S"].iloc[i] * 1.5
    got2 = si.f3_components(dict(D, basis={"沪深300": b}), "沪深300")[1].s
    assert got2.iloc[i] == pytest.approx(got.iloc[i - 1])             # 不足 7 天的合约不算，沿用前一天（最多 3 天）


def test_f3_basis_clip_and_scale_bad():
    D, ann, days = with_f3(base_D(), 0)
    b = D["basis"]["沪深300"].copy()
    far = int(np.argmax(days >= 20))
    b.iloc[far, b.columns.get_loc("F")] = b["S"].iloc[far] * 1.5
    s = si.f3_components(dict(D, basis={"沪深300": b}), "沪深300")[1].s
    assert s.iloc[far] == pytest.approx(si.BASIS_CLIP)                # 超大基差被截到 40%
    b2 = D["basis"]["沪深300"].copy()
    b2["scale_bad"] = False
    b2.iloc[far, b2.columns.get_loc("scale_bad")] = True
    b2.iloc[far, b2.columns.get_loc("F")] = b2["S"].iloc[far] * 1.01
    s2 = si.f3_components(dict(D, basis={"沪深300": b2}), "沪深300")[1].s
    assert s2.iloc[far] == pytest.approx(s2.iloc[far - 1])            # 口径有问题的点不算（沿用前一天）


def test_f3_works_with_only_one_of_the_two_sources():
    D, _, _ = with_f3(base_D(), 0)
    only_rank = dict(D, basis={})
    only_basis = dict(D, rank_tot={})
    assert [c.name for c in si.f3_components(only_rank, "沪深300")] == ["前20席净持仓失衡度"]
    assert [c.name for c in si.f3_components(only_basis, "沪深300")] == ["主力合约年化基差"]
    assert si.f3_components(dict(D, basis={}, rank_tot={}), "沪深300") == []
    assert np.isfinite(_res(only_rank).raw_scores["short"]["f3"].iloc[-1])


def test_f3_imbalance_formula():
    D, _, _ = with_f3(base_D(), 0)
    c = si.f3_components(D, "沪深300")[0]
    t = D["rank_tot"]["沪深300"]
    np.testing.assert_allclose(c.s.to_numpy(), ((t["long"] - t["short"]) / (t["long"] + t["short"])).to_numpy())


# ───────────── ④ ─────────────
def test_f4_uses_buy_ratio_with_crowd_rule_and_ignores_lending():
    D = with_f4(base_D(), 0)
    comps = si.f4_components(D, "沪深300")
    assert [(c.name, c.crowd) for c in comps] == [("融资买入占比", "upper"), ("融资余额", None)]
    g = D["mg"]["沪深300"].copy()
    g["rq_bal"] = np.random.default_rng(1).random(N) * 100
    g["rq_cov"] = 1.0
    D2 = dict(D, mg={"沪深300": g})
    pd.testing.assert_frame_equal(_res(D).raw_scores["short"], _res(D2).raw_scores["short"])        # 融券只展示、不评分


def test_f4_record_high_buy_ratio_is_flagged_crowded_and_not_scored_as_max_bullish():
    D = with_f4(base_D(), +1)
    res = _res(D)
    assert res.flags["f4_crowd"].iloc[-1]
    ratio_part = next(p for p in res.parts["f4"] if p["crowd"] == "upper")
    assert ratio_part["p"].iloc[-1] > 0.9
    assert ratio_part["lvl"].iloc[-1] < 0.0                          # 分位 > 90%：水平分已经回落到负值
    assert _last(res, "f4", "short", "mom") > 0.5                    # 但动量仍然是强的


def test_f4_missing_columns_are_tolerated():
    D = with_f4(base_D(), 0)
    g = D["mg"]["沪深300"].drop(columns=["ratio"])
    assert [c.name for c in si.f4_components(dict(D, mg={"沪深300": g}), "沪深300")] == ["融资余额"]
    assert si.f4_components(dict(D, mg={}), "沪深300") == []
    assert si.f4_components(dict(D, mg={"沪深300": pd.DataFrame()}), "沪深300") == []


# ───────────── ⑥ ⑦ 的数据处理 ─────────────
def test_f6_directions_and_stale_series_are_dropped():
    D = with_f6(base_D(), 0)
    cb = D["cb_series"]
    comps = {c.name: c for c in si.f6_components(D)}
    np.testing.assert_allclose(comps["KWEB÷A50（离岸成长风险偏好）"].s.to_numpy(), np.log(cb["kweb_a50"]).to_numpy())
    np.testing.assert_allclose(comps["AH溢价指数 HSAHP"].s.to_numpy(), -np.log(cb["hsahp"]).to_numpy())
    np.testing.assert_allclose(comps["美债10Y收益率(%)"].s.to_numpy(), -cb["us10y"].to_numpy())
    np.testing.assert_allclose(comps["中债10Y收益率(%)"].s.to_numpy(), cb["cn10y"].to_numpy())
    stale = cb.copy()
    stale.iloc[-30:, stale.columns.get_loc("kweb_a50")] = stale["kweb_a50"].iloc[-31]      # 停更：30 天完全不变
    c = next(c for c in si.f6_components(dict(D, cb_series=stale)) if c.name.startswith("KWEB"))
    assert c.s.iloc[-31 + si.STALE_RUN - 1:].isna().sum() >= 30 - si.STALE_RUN
    assert c.s.iloc[-1] != c.s.iloc[-1]


def test_f6_skips_missing_or_short_columns():
    D = with_f6(base_D(), 0)
    assert len(si.f6_components(dict(D, cb_series=D["cb_series"].drop(columns=["hsahp", "cn10y"])))) == 2
    assert si.f6_components(dict(D, cb_series=None)) == []
    assert si.f6_components(dict(D, cb_series=D["cb_series"].iloc[:10])) == []


def test_f7_is_negative_log_rate():
    D = with_f7(base_D(), 0)
    (c,) = si.f7_components(D)
    np.testing.assert_allclose(c.s.to_numpy(), -np.log(D["fx_rate"].to_numpy()))
    assert si.f7_components(dict(D, fx_rate=None)) == []
    assert si.f7_components(dict(D, fx_rate=D["fx_rate"].iloc[:10])) == []


# ───────────── 小工具 ─────────────
def test_roll_sum_scales_partial_windows():
    x = pd.Series(np.arange(1.0, 11.0))
    full = si._roll_sum(x, 5)
    assert full.iloc[4] == 15.0 and np.isnan(full.iloc[2])
    assert full.iloc[3] == pytest.approx(10.0 / 4 * 5)           # 开头只有 4 天：允许缺 1 天，折算成 5 天
    y = x.copy()
    y.iloc[7] = np.nan                                              # 窗口 [4..8] 缺一天：(5+6+7+9)/4*5
    assert si._roll_sum(y, 5).iloc[8] == pytest.approx((5 + 6 + 7 + 9) / 4 * 5)
    y.iloc[6] = np.nan                                              # 缺两天：不够 4/5
    assert np.isnan(si._roll_sum(y, 5).iloc[8])


def test_drop_stale_marks_only_long_runs_and_only_after_they_happen():
    s = pd.Series([1.0, 2, 2, 2, 3] + [4.0] * 14 + [5.0])
    out = si._drop_stale(s, max_run=10)
    assert out.iloc[:15].notna().all()                              # 前 10 个 4.0 保留（含第一个）
    assert out.iloc[15:19].isna().all() and out.iloc[19] == 5.0
    cut = si._drop_stale(s.iloc[:16], max_run=10)
    pd.testing.assert_series_equal(out.iloc[:16], cut)               # 只用已发生的数据：截掉未来，过去不变


def test_equal_weight_cfg():
    cfg = si.equal_weight_cfg()
    for h in cfg["horizons"]:
        assert sum(cfg["weights"][h].values()) == pytest.approx(1.0) and len(set(cfg["weights"][h].values())) == 1
    assert cfg["window"] == fs.settings()["window"]


# ───────────── 整体：上证50、缺数据、没有未来函数 ─────────────
def full_D(seed=0):
    D = base_D(seed)
    D = with_f1(D, 0)
    D = with_f2(D, 0)
    D, _, _ = with_f3(D, 0)
    D = with_f4(D, 0)
    D = with_f6(D, 0)
    return with_f7(D, 0)


def test_sse50_has_five_factors_and_hs300_seven():
    out = si.score_all(full_D())
    assert out["沪深300"].applicable == list(fs.FACTORS)
    assert out["上证50"].applicable == ["f2", "f3", "f4", "f5", "f7"]
    inputs, _ = si.index_inputs(full_D(), "上证50")
    assert "f1" not in inputs and "f6" not in inputs
    for h in ("short", "mid"):
        assert out["上证50"].weights[h].sum() == pytest.approx(1.0)


def test_missing_datasets_do_not_crash_and_flag_insufficient_data():
    D = base_D()
    res = si.score_all(D)["沪深300"]
    assert res.scores["short"]["f5"].notna().any()
    assert res.frame["short"]["composite"].isna().all()              # 只有 ⑤：权重不到 70%
    assert fs.verdict_text(res.latest("short")["state"]) == "数据不足"
    empty = dict(D, idx_close=D["idx_close"].iloc[:10])
    assert si.score_all(empty) == {}                                 # 日历太短：不输出
    assert si.score_all(dict(D, idx_close=D["idx_close"][["000300"]]), names=["上证50"]) == {}


def test_all_seven_factors_produce_a_composite():
    res = si.score_all(full_D())["沪深300"]
    f = res.frame["short"]
    assert f["composite"].notna().sum() > 150 and f["avail"].iloc[-1] == pytest.approx(1.0)
    assert f["composite"].abs().max() <= 100


def test_no_look_ahead_end_to_end():
    """把截止日之后的所有输入数据（指数、板块、ETF、融资、期指、跨境、汇率）都大幅改掉：截止日及之前的结果不应有任何变化。"""
    D = full_D(3)
    cut = CAL[-60]

    def bump(x):
        if x is None:
            return None
        y = x.copy()
        late = y.index > cut
        num = y.select_dtypes("number").columns if isinstance(y, pd.DataFrame) else None
        if isinstance(y, pd.DataFrame):
            y.loc[late, num] = y.loc[late, num] * 1.8 + 5.0
        else:
            y[late] = y[late] * 1.8 + 5.0
        return y

    D2 = dict(D)
    for k in ("idx_close", "sec_close", "flow", "aum", "cb_series", "fx_rate"):
        D2[k] = bump(D[k])
    D2["mg"] = {k: bump(v) for k, v in D["mg"].items()}
    D2["rank_tot"] = {k: bump(v) for k, v in D["rank_tot"].items()}
    b = {}
    for k, v in D["basis"].items():
        v = v.copy()
        v.loc[v.index > cut, ["F", "S"]] = v.loc[v.index > cut, ["F", "S"]].to_numpy() * 1.3
        b[k] = v
    D2["basis"] = b
    for lag in (False, True):
        a, c = si.score_all(D, lag_t1=lag), si.score_all(D2, lag_t1=lag)
        for nm in a:
            for h in ("short", "mid"):
                pd.testing.assert_frame_equal(a[nm].frame[h].loc[:cut], c[nm].frame[h].loc[:cut], check_exact=False, atol=1e-9)
                pd.testing.assert_frame_equal(a[nm].contrib[h].loc[:cut], c[nm].contrib[h].loc[:cut], check_exact=False, atol=1e-9)
            pd.testing.assert_frame_equal(a[nm].flags.loc[:cut], c[nm].flags.loc[:cut])
    late_a = si.score_all(D)["沪深300"].frame["short"]["raw"].loc[cut:].dropna().to_numpy()
    late_c = si.score_all(D2)["沪深300"].frame["short"]["raw"].loc[cut:].dropna().to_numpy()
    assert not np.allclose(late_a, late_c)                           # 反向检查：改了数据，未来的结果确实变了


def test_asof_gives_the_same_numbers_as_slicing_the_full_run():
    D = full_D(5)
    cut = CAL[-40]
    full, part = si.score_all(D), si.score_all(D, asof=cut)
    for nm in part:
        assert part[nm].cal[-1] == cut
        for h in ("short", "mid"):
            pd.testing.assert_frame_equal(full[nm].frame[h].loc[:cut], part[nm].frame[h], check_exact=False, atol=1e-9)
            pd.testing.assert_frame_equal(full[nm].scores[h].loc[:cut], part[nm].scores[h], check_exact=False, atol=1e-9)


def test_strict_mode_only_delays_etf_and_margin():
    D = full_D(2)
    live, strict = si.score_all(D)["沪深300"], si.score_all(D, lag_t1=True)["沪深300"]
    for f in fs.FACTORS:
        a, b = strict.raw_scores["short"][f], live.raw_scores["short"][f]
        if f in fs.LAG_T1:
            pd.testing.assert_series_equal(a, b.shift(1))
        else:
            pd.testing.assert_series_equal(a, b)


def test_summary_table():
    D = full_D(1)
    res = si.score_all(D)
    old = {"沪深300": pd.DataFrame({"avg_score": np.linspace(-1, 1, N), "verdict": "🔴 偏多共振"}, index=CAL)}
    t = si.summary_table(res, "short", old=old)
    assert list(t["指数"]) == ["沪深300", "上证50"]
    assert {"综合分", "5日变化", "判断", "权重一致率", "数据覆盖", "旧综合分(±1平均)", "旧判断"} <= set(t.columns)
    row = t.iloc[0]
    assert row["旧综合分(±1平均)"] == pytest.approx(1.0) and row["旧判断"] == "🔴 偏多共振"
    assert 0 <= row["权重一致率"] <= 1 and row["数据覆盖"] == pytest.approx(1.0)
    assert pd.isna(t.iloc[1].get("旧综合分(±1平均)"))
    earlier = si.summary_table(res, "short", asof=CAL[-30], with_agreement=False)
    assert earlier.iloc[0]["日期"] == CAL[-30].date() and pd.isna(earlier.iloc[0]["权重一致率"])


def test_verdict_text():
    assert fs.verdict_text(1.0) == "偏多" and fs.verdict_text(-1.0) == "偏空"
    assert fs.verdict_text(0.0) == "中性" and fs.verdict_text(np.nan) == "数据不足" and fs.verdict_text(None) == "数据不足"
    assert fs.verdict_text(0.0, 2, 0) == "中性（偏多待确认 2/3）"
    assert fs.verdict_text(0.0, 0, 1, days=3) == "中性（偏空待确认 1/3）"
