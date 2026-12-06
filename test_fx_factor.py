"""python -m pytest test_fx_factor.py -q （⑦ 汇率因子，纯计算，不联网）"""
import numpy as np
import pandas as pd

import analytics as an

DAYS = pd.bdate_range("2026-01-05", periods=120)


def proxy(symbol, values, dates=DAYS):
    return pd.DataFrame({"date": dates[:len(values)], "symbol": symbol, "close": values})


def signal(values, symbol="USDCNY_MID", **kw):
    out, info = an.fx_factor_frame(proxy(symbol, values), DAYS, **kw)
    return out, info


def test_direction_of_the_signal():
    rising = 7.0 * (1 + 0.0008) ** np.arange(120)        # 人民币贬值 -> 偏空
    falling = 7.0 * (1 - 0.0008) ** np.arange(120)       # 人民币升值 -> 偏多
    flat = 7.0 + 0.001 * np.sin(np.arange(120))
    assert signal(rising)[0]["sig"].iloc[-1] == -1
    assert signal(falling)[0]["sig"].iloc[-1] == 1
    assert signal(flat)[0]["sig"].iloc[-1] == 0
    assert signal(rising)[0]["sig"].iloc[:23].isna().all()          # 样本不足时是缺失，不是 0
    assert signal(rising, cfg={"eps": 0.05})[0]["sig"].iloc[-1] == 0


def test_stale_data_becomes_missing_not_neutral():
    out, info = signal(np.linspace(7.0, 7.1, 60))
    assert out["rate"].iloc[59] == 7.1 and out["rate"].iloc[61] == 7.1      # 短暂缺几天：沿用
    assert np.isnan(out["rate"].iloc[-1]) and np.isnan(out["sig"].iloc[-1])  # 长期没更新：缺失
    assert info["last_obs"] == str(DAYS[59].date())


def test_offshore_rate_has_no_look_ahead():
    values = 7.0 + np.arange(120) * 0.001
    out, info = signal(values, symbol="USDCNH")
    assert info["symbol"] == "USDCNH"
    for i in (30, 31, 77):                 # A股 T 日只能看到纽约 T-1 的收盘
        assert out["rate"].iloc[i] == values[i - 1]
    cut, _ = an.fx_factor_frame(proxy("USDCNH", values), DAYS[:80])
    pd.testing.assert_series_equal(cut["sig"], out["sig"].iloc[:80], check_freq=False)


def test_prefers_offshore_unless_the_other_source_is_much_fresher():
    both = pd.concat([proxy("USDCNH", np.full(120, 7.0)), proxy("USDCNY_MID", np.full(120, 7.2))])
    assert an.fx_factor_frame(both, DAYS)[1]["symbol"] == "USDCNH"
    old = pd.concat([proxy("USDCNH", np.full(60, 7.0)), proxy("USDCNY_MID", np.full(120, 7.2))])
    assert an.fx_factor_frame(old, DAYS)[1]["symbol"] == "USDCNY_MID"
    assert an.fx_factor_frame(proxy("KWEB", [1.0]), DAYS)[1] == {}
    assert an.fx_factor_frame(pd.DataFrame(columns=["date", "symbol", "close"]), DAYS)[0].empty


def test_overview_counts_seven_factors_and_backtests_fx():
    close = pd.Series(4000 * np.cumprod(1 + np.random.default_rng(1).normal(0, 0.01, 120)), index=DAYS)
    fx, _ = signal(7.0 * (1 - 0.0008) ** np.arange(120))
    empty = pd.DataFrame()
    base = an.overview_index_history(close, empty, empty, pd.Series(dtype=float), empty, {})
    with_fx = an.overview_index_history(close, empty, empty, pd.Series(dtype=float), empty, {}, fx_df=fx)
    assert base["f7"].isna().all() and base["n_active"].iloc[-1] == 1
    assert with_fx["f7"].iloc[-1] == 1 and with_fx["n_active"].iloc[-1] == 2
    assert with_fx["core_score"].equals(base["core_score"])
    sse50 = an.overview_index_history(close, empty, empty, pd.Series(dtype=float), empty, {}, is_sse50=True, fx_df=fx)
    assert sse50["f7"].iloc[-1] == 1 and sse50[["f1", "f6"]].isna().all().all()
    _, factors = an.overview_backtest(close, with_fx)
    assert "⑦ 汇率" in set(factors["因子"])
