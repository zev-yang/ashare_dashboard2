"""python -m pytest test_data_layer.py -q  （数据层改动：融券字段、批量写盘、ETF 拆分保护、演示模式安全；不联网）"""
import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest

import analytics as an
import autoupdate
import fetchers

HERE = pathlib.Path(__file__).resolve().parent


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(fetchers.config, "CACHE_DIR", tmp_path)
    return tmp_path


def margin_rows(day, codes=("600000", "000001"), lending=True):
    d = {"date": pd.Timestamp(day), "code": list(codes), "rz_balance": 1e8, "rz_buy": 1e7, "rz_repay": 9e6}
    if lending:
        d.update(rq_balance=[1e6, 2e6][:len(codes)], rq_vol=1e5, rq_sell=1e4)
    return pd.DataFrame(d)


# ───────────── 融券字段 ─────────────
def test_old_files_and_old_frames_still_work(cache):
    legacy = margin_rows("2026-01-05", lending=False)
    legacy.to_csv(cache / "margin.csv", index=False)                       # 旧版本写的文件：没有融券三列
    old = fetchers.read_ds("margin")
    assert list(old.columns) == fetchers.SCHEMAS["margin"] and old["rq_balance"].isna().all()
    assert fetchers.append_ds("margin", margin_rows("2026-01-06", lending=False)) == 2   # 旧版导入的明细也不会报错
    assert fetchers.append_ds("margin", margin_rows("2026-01-07")) == 2
    got = fetchers.read_ds("margin")
    assert got["date"].nunique() == 3 and got.groupby("date")["rq_balance"].apply(lambda s: s.notna().any()).tolist() == [False, False, True]
    fetchers.append_ds("margin", margin_rows("2026-01-06"))                # 同一天重抓：用新的覆盖旧的
    assert len(fetchers.read_ds("margin")) == 6 and fetchers.read_ds("margin")["rq_balance"].notna().sum() == 4


def test_normalize_margin_picks_lending_columns_and_not_the_combined_balance():
    szse = pd.DataFrame({"证券代码": ["000001", "000002"], "证券简称": ["a", "b"], "融资买入额": [1.0, 2.0], "融资余额": [10.0, 20.0],
                         "融券卖出量": [5.0, 6.0], "融券余量": [7.0, 8.0], "融券余额": [70.0, 80.0], "融资融券余额": [999.0, 999.0]})
    out = fetchers.normalize_margin(szse, "2026-01-05")
    assert out["rq_balance"].tolist() == [70.0, 80.0] and out["rq_vol"].tolist() == [7.0, 8.0] and out["rq_sell"].tolist() == [5.0, 6.0]
    assert out["rz_balance"].tolist() == [10.0, 20.0] and out["rz_repay"].isna().all()
    sse = pd.DataFrame({"标的证券代码": ["600000"], "融资余额": [10.0], "融资买入额": [1.0], "融资偿还额": [1.0],
                        "融券余量": [3.0], "融券卖出量": [1.0], "融券偿还量": [1.0]})            # 沪市明细没有融券余额
    out = fetchers.normalize_margin(sse, "2026-01-05")
    assert out["rq_balance"].isna().all() and out["rq_vol"].tolist() == [3.0]
    bare = sse[["标的证券代码", "融资余额", "融资买入额"]]                                          # 连融券列都没有：照样能解析
    assert fetchers.normalize_margin(bare, "2026-01-05")["rq_vol"].isna().all()


def test_margin_group_sums_lending_balance_and_stays_optional():
    days = pd.bdate_range("2026-01-05", periods=3)
    rows = pd.concat([margin_rows(d) for d in days], ignore_index=True)
    amount = pd.DataFrame(1e9, index=days, columns=["600000", "000001"])
    g = an.margin_group(rows, ["600000", "000001", "000002"], amount)
    assert np.allclose(g["rq_bal"], 0.03) and np.allclose(g["rq_cov"], 2 / 3)                # (1e6+2e6)/1e8 亿元
    assert "rq_bal" not in an.margin_group(rows.drop(columns=["rq_balance"]), ["600000"], amount).columns
    assert "rq_bal" not in an.margin_group(rows.assign(rq_balance=np.nan), ["600000"], amount).columns


# ───────────── 批量写盘 / 回补 ─────────────
def test_batch_writer_gives_the_same_file_as_writing_every_day(cache, monkeypatch):
    frames = [margin_rows(d) for d in pd.bdate_range("2026-01-05", periods=7)]
    sink = fetchers._BatchWriter("margin", every=3)
    assert [sink.add(f) for f in frames] == [2] * 7 and sink.add(None) == 0 and sink.add(frames[0].iloc[0:0]) == 0
    sink.flush()
    key = ["date", "code"]
    batched = fetchers.read_ds("margin").sort_values(key).reset_index(drop=True)
    (cache / "margin.csv").unlink()
    for f in frames:
        fetchers.append_ds("margin", f)
    pd.testing.assert_frame_equal(batched, fetchers.read_ds("margin").sort_values(key).reset_index(drop=True))


def test_update_range_counts_and_flushes_even_when_interrupted(cache, monkeypatch):
    days = list(pd.bdate_range("2026-01-05", periods=8))
    monkeypatch.setattr(fetchers, "trading_days", lambda s, e: days)
    calls = []

    def fake(d):
        calls.append(d)
        if d == days[2]:
            raise ValueError("尚未发布")
        return margin_rows(d)
    monkeypatch.setitem(fetchers.FETCHERS, "margin", fake)
    log = fetchers.update_range("margin", days[0], days[-1])
    assert log[0].startswith("margin: 新增 7 个交易日") and "失败/尚未发布 1 天" in log[0]
    assert fetchers.read_ds("margin")["date"].nunique() == 7

    boom = {"n": 0}

    def progress(frac, text):
        boom["n"] += 1
        if boom["n"] == 5:
            raise RuntimeError("页面被刷新打断")        # Streamlit 重跑时回调会抛异常
    (cache / "margin.csv").unlink()
    monkeypatch.setitem(fetchers.FETCHERS, "margin", margin_rows)
    with pytest.raises(RuntimeError):
        fetchers.update_range("margin", days[0], days[-1], progress)
    assert fetchers.read_ds("margin")["date"].nunique() == 5       # 打断前抓到的 5 天已经落盘，没有丢


def test_refetch_margin_lending_only_asks_for_days_without_it(cache, monkeypatch):
    days = pd.bdate_range("2026-01-05", periods=5)
    fetchers.append_ds("margin", pd.concat([margin_rows(d, lending=(i >= 3)) for i, d in enumerate(days)], ignore_index=True))
    asked = []
    monkeypatch.setitem(fetchers.FETCHERS, "margin", lambda d: asked.append(d) or margin_rows(d))
    log = fetchers.refetch_margin_lending(days=10)
    assert asked == list(days[:3]) and "需要补 3 天，成功 3 天，失败 0 天" in log[0]
    assert fetchers.read_ds("margin")["rq_balance"].notna().all()
    asked.clear()
    assert fetchers.refetch_margin_lending(days=10)[0].endswith("成功 0 天，失败 0 天") and asked == []


def sh_sz_rows(day):
    """免费源下载的样子：沪市（600000）有融券余量但没有余额，深市（000001）三列都有。"""
    d = margin_rows(day)
    d.loc[d["code"] == "600000", "rq_balance"] = np.nan
    return d


def test_refetch_margin_lending_with_tushare_repairs_days_that_only_have_shenzhen_balances(cache, monkeypatch):
    days = pd.bdate_range("2026-01-05", periods=4)
    fetchers.append_ds("margin", pd.concat([sh_sz_rows(d) for d in days[:3]] + [margin_rows(days[3])], ignore_index=True))
    monkeypatch.setattr(fetchers.tsrc, "available", lambda: True)
    monkeypatch.setattr(fetchers.config, "SOURCE", "auto", raising=False)
    asked = []
    monkeypatch.setitem(fetchers.FETCHERS, "margin", lambda d: asked.append(d) or margin_rows(d))
    log = fetchers.refetch_margin_lending(days=10)
    assert asked == list(days[:3]) and "需要补 3 天，成功 3 天" in log[0]     # 有 rq_vol 也不算"齐"：看的是融券余额的覆盖
    assert fetchers.read_ds("margin")["rq_balance"].notna().all()
    asked.clear()
    assert fetchers.refetch_margin_lending(days=10)[0].endswith("成功 0 天，失败 0 天") and asked == []


def test_refetch_margin_lending_without_tushare_does_not_retry_days_it_cannot_fix(cache, monkeypatch):
    days = pd.bdate_range("2026-01-05", periods=4)
    fetchers.append_ds("margin", pd.concat([margin_rows(days[0], lending=False)] + [sh_sz_rows(d) for d in days[1:]], ignore_index=True))
    monkeypatch.setattr(fetchers.tsrc, "available", lambda: False)
    monkeypatch.setattr(fetchers.config, "SOURCE", "auto", raising=False)
    asked = []
    monkeypatch.setitem(fetchers.FETCHERS, "margin", lambda d: asked.append(d) or sh_sz_rows(d))
    log = fetchers.refetch_margin_lending(days=10)
    assert asked == [days[0]] and "需要补 1 天" in log[0]                    # 完全没有融券列的那天，免费源至少能补深市
    assert any("另有 3 天只含深市" in x and "Tushare" in x for x in log)


def test_lending_view_hides_days_before_the_coverage_changed():
    import score_tables as stb
    idx = pd.bdate_range("2026-01-05", periods=40)
    g = pd.DataFrame({"rq_bal": np.r_[np.full(30, 50.0), np.full(10, 128.0)], "rq_cov": np.r_[np.full(30, 0.37), np.full(10, 1.0)]}, index=idx)
    v = stb.lending_view(g, idx[-1])
    assert v["hidden"] == 30 and len(v["series"]) == 10 and v["series"].eq(128.0).all()
    assert v["since"] == idx[30].date() and v["cov_before"] == 0.37 and v["cov_now"] == 1.0
    early = stb.lending_view(g, idx[20])                                      # 选到更早的日期：那时覆盖率没变过，不隐藏
    assert early["hidden"] == 0 and len(early["series"]) == 21
    steady = stb.lending_view(g.assign(rq_cov=0.94), idx[-1])                 # 覆盖率一直是 94%（有些成分股本来就没有融券）：不隐藏
    assert steady["hidden"] == 0 and len(steady["series"]) == 40
    wobble = stb.lending_view(g.assign(rq_cov=np.r_[np.full(30, 0.95), np.full(10, 1.0)]), idx[-1])
    assert wobble["hidden"] == 0                                              # 95% → 100%：在 90% 容差内
    nocov = stb.lending_view(g.drop(columns="rq_cov"), idx[-1])
    assert nocov["hidden"] == 0 and len(nocov["series"]) == 40
    assert stb.lending_view(g.drop(columns="rq_bal"), idx[-1]) is None and stb.lending_view(None, idx[-1]) is None
    assert stb.lending_view(g.assign(rq_bal=np.nan), idx[-1]) is None


def test_refetch_margin_lending_without_any_margin_data(cache):
    assert "还没有" in fetchers.refetch_margin_lending(5)[0]


def test_deep_backfill_asks_every_dataset_for_the_requested_days(monkeypatch):
    seen = []
    monkeypatch.setattr(fetchers, "download_futures", lambda d, p=None: seen.append(("fut", d)) or ["f"])
    monkeypatch.setattr(fetchers, "download_margin", lambda d, p=None: seen.append(("mar", d)) or ["m"])
    monkeypatch.setattr(fetchers, "incremental_update", lambda n, d, p=None: seen.append((n, d)) or ["e"])
    log = fetchers.deep_backfill(900)
    assert seen == [("fut", 900), ("mar", 900), ("etf_shares", 900)] and log[1:] == ["f", "m", "e"] and "900" in log[0]
    assert fetchers.deep_backfill()[0].count("750") == 1                                    # 默认值来自 config.SCORE


# ───────────── ETF 份额拆分 ─────────────
def test_split_day_is_not_counted_as_a_subscription():
    days = pd.bdate_range("2026-01-05", periods=8)
    sh = pd.DataFrame({"510300": [1e9, 1.01e9, 1.02e9, 2.04e9, 2.05e9, 2.06e9, 1.0e9, 1.0e9],     # 第4天 1拆2；第7天大额赎回约一半
                       "510050": [5e8] * 8}, index=days)
    px = pd.DataFrame({"510300": [4.0, 4.0, 4.0, 2.0, 2.0, 2.0, 2.0, 2.0], "510050": [3.0] * 8}, index=days)
    shares = sh.reset_index(names="date").melt(id_vars="date", var_name="code", value_name="shares")
    flow, aum = an.etf_flow_wide(shares, px)
    assert np.isnan(flow["510300"].iloc[3])                                  # 拆分当天：不算申赎
    assert abs(flow["510300"].iloc[4] - 0.01e9 * 2 / 1e8) < 1e-9             # 拆分后正常
    assert flow["510300"].iloc[6] < -15                                      # 真实的大额赎回（份额降近一半、价格没变）照常保留
    assert abs(aum["510300"].iloc[3] - aum["510300"].iloc[2]) / aum["510300"].iloc[2] < 0.03    # 规模连续
    raw, _ = an.etf_flow_wide(shares, px, split_guard=False)
    assert raw["510300"].iloc[3] > 15                                        # 不加保护时就是那笔假的巨额申购（约 20 亿，平时每天不到 1 亿）
    merged = pd.DataFrame({"510300": [1e9, 5e8], "510050": [1e9, 1e9]}, index=days[:2])
    px2 = pd.DataFrame({"510300": [2.0, 4.0], "510050": [3.0, 3.0]}, index=days[:2])          # 2合1（份额÷2、价格×2）
    s2 = merged.reset_index(names="date").melt(id_vars="date", var_name="code", value_name="shares")
    assert np.isnan(an.etf_flow_wide(s2, px2)[0]["510300"].iloc[1])


# ───────────── 演示模式安全 ─────────────
def load_config_copy(monkeypatch, demo):
    """把 config.py 加载成独立副本（不碰真正的 config 模块，也不创建目录）。"""
    monkeypatch.setattr(pathlib.Path, "mkdir", lambda *a, **k: None)
    monkeypatch.setenv("ASHARE_DAILY_DIR", "placeholder")                    # 让 monkeypatch 负责在测试结束时还原
    monkeypatch.delenv("ASHARE_DAILY_DIR")
    monkeypatch.setenv("ASHARE_DEMO", "1") if demo else monkeypatch.delenv("ASHARE_DEMO", raising=False)
    spec = importlib.util.spec_from_file_location("config_probe", HERE / "config.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_demo_mode_never_points_at_the_real_daily_folder(monkeypatch):
    demo = load_config_copy(monkeypatch, demo=True)
    assert demo.DEMO and demo.DATA_ROOT.name == "data_demo" and demo.DATA_ROOT in demo.DAILY_DIR.parents
    assert "ashare_data" not in str(demo.DAILY_DIR) and "ashare_data" not in str(demo.CACHE_DIR)
    real = load_config_copy(monkeypatch, demo=False)                         # 没开演示：和以前完全一样
    assert not real.DEMO and str(real.DAILY_DIR) == r"E:\ashare_data\daily" and real.DATA_ROOT.name == "data"


def test_auto_update_refuses_to_run_in_demo_mode(cache, monkeypatch):
    """演示模式的数据全是随机模拟的：网页定时检查和 auto_update.py（含 --force）都不许联网写入，否则真实行情会混进演示目录。"""
    friday_evening = "2026-12-04 19:00"                                      # 周五收盘后：非演示模式下这是会触发更新的时间
    monkeypatch.setattr(autoupdate.config, "DEMO", False)
    assert autoupdate.should_run(friday_evening, force=True) == (True, "手动强制")     # 对照：关掉演示后，--force 照常放行
    monkeypatch.setattr(autoupdate.config, "DEMO", True)
    for force in (False, True):
        run_it, why = autoupdate.should_run(friday_evening, force=force)
        assert run_it is False and "演示模式" in why


def test_score_config_is_consistent(monkeypatch):
    cfg = load_config_copy(monkeypatch, demo=True).SCORE
    for h in cfg["horizons"]:
        assert abs(sum(cfg["weights"][h].values()) - 1.0) < 1e-9 and set(cfg["weights"][h]) == {f"f{i}" for i in range(1, 8)}
    assert set(cfg["level_share"]) == set(cfg["weights"]["short"]) and all(0 < v < 1 for v in cfg["level_share"].values())
