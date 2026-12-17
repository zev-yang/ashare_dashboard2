"""score_report.py 的测试：合成数据检查结构 / 文字 / JSON；再用演示数据真跑一遍命令行。

运行：  python -m pytest test_score_report.py -q
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import factor_score as fs
import score_inputs as si
import score_report as sr
from test_score_inputs import CAL, N, full_D

ROOT = Path(__file__).parent


@pytest.fixture(scope="module")
def rep():
    D = full_D(4)
    old = {"沪深300": pd.DataFrame({"avg_score": np.sin(np.arange(N) / 9.0), "verdict": "⚪ 震荡分化"}, index=CAL)}
    return sr.build_report(D, old=old), D


def test_build_report_structure(rep):
    r, D = rep
    assert set(r) == {"meta", "coverage", "hist", "latest", "evals", "flags"}
    assert list(r["evals"]) == ["沪深300", "上证50"]
    assert set(r["evals"]["沪深300"]) == {"short", "mid"}
    e = r["evals"]["沪深300"]["mid"]
    assert e["hold"] == [10, 20, 30] and "old" in e and "equal" in e
    assert "old" not in r["evals"]["上证50"]["short"]                        # 没给旧版面板的指数：不出对照
    assert list(r["evals"]["上证50"]["short"]["factors"]) == ["f2", "f3", "f4", "f5", "f7"]
    m = r["meta"]
    assert m["lag_t1"] is True and m["first_date"] == str(CAL[0].date()) and m["last_date"] == str(CAL[-1].date())
    assert m["weights"]["short"]["f3"] == fs.settings()["weights"]["short"]["f3"]


def test_names_filter_and_empty_input():
    D = full_D(4)
    r = sr.build_report(D, names=["中证500"] if "中证500" in D["indexes"] else ["上证50"])
    assert list(r["evals"]) == ["上证50"]
    with pytest.raises(ValueError, match="没有可评分的指数"):
        sr.build_report(dict(D, idx_close=D["idx_close"].iloc[:10]))


def test_asof_is_respected_and_report_matches_a_shorter_history():
    D = full_D(4)
    cut = CAL[-80]
    a = sr.build_report(D, asof=cut)
    assert a["meta"]["last_date"] == str(cut.date()) and a["meta"]["asof"] == str(cut.date())
    # 截止日的最新评分：和完整历史（同样的严格口径）里同一天的评分一致（因果性）
    lt = si.score_all(D, lag_t1=True)["沪深300"].latest("short", asof=cut)
    t_cut = a["latest"]["short"].set_index("指数")
    assert t_cut.loc["沪深300", "综合分"] == pytest.approx(lt["composite"])


def test_no_lag_flag_is_recorded_and_changes_the_numbers():
    D = full_D(4)
    strict, loose = sr.build_report(D, lag_t1=True), sr.build_report(D, lag_t1=False)
    assert loose["meta"]["lag_t1"] is False
    a = strict["evals"]["沪深300"]["short"]["factors"]["f2"]["ic"][5]["ic"]
    b = loose["evals"]["沪深300"]["short"]["factors"]["f2"]["ic"][5]["ic"]
    assert a != b
    assert "未**滞后" in sr.render_markdown(loose)


def test_render_full_and_compact(rep):
    r, _ = rep
    full, compact = sr.render_markdown(r), sr.render_markdown(r, compact=True)
    for must in ("# 加权评分检验报告", "### 0.1 综合分", "### 0.2 需要警惕的因子", "### 0.3 最新评分", "## 1. 数据覆盖", "## 2. 分指数检验",
                 "### 沪深300 · 短期", "### 上证50 · 中期", "## 3. 各因子历史长度", "旧综合分（±1 平均）"):
        assert must in full, must
    assert "# 加权评分检验摘要" in compact and "## 1. 因子 × 指数" in compact and "## 2. 综合分状态分组" in compact
    assert "## 1. 数据覆盖" not in compact and "各因子历史长度" not in compact
    assert len(compact.splitlines()) < len(full.splitlines())
    assert len(compact.splitlines()) < 170                                    # 摘要要能直接贴进对话
    for text in (full, compact):
        assert "nan" not in text.lower().replace("financ", "")                  # 空值一律显示 —，不出现 nan
        assert "权重 · 短期（5–10 日） · 动量窗口 5 / 10 日" in text
    assert full.count("|---|") >= 10 and "—" in full


def test_markdown_tables_are_well_formed(rep):
    r, _ = rep
    lines = sr.render_markdown(r).splitlines()
    i = 0
    n_tables = 0
    while i < len(lines):
        if lines[i].startswith("| ") and i + 1 < len(lines) and lines[i + 1].startswith("|---"):
            width = lines[i].count("|")
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                assert lines[j].count("|") == width, lines[j]
                j += 1
            n_tables += 1
            i = j
        else:
            i += 1
    assert n_tables == 17          # 摘要 3 + 分指数 4×3 + 历史长度 2


def test_json_is_strict_and_small(rep):
    r, _ = rep

    def boom(x):
        raise ValueError(f"non-strict JSON constant {x}")
    txt = sr.to_json(r)
    d = json.loads(txt, parse_constant=boom)                                   # 不能含 NaN / Infinity
    assert d["meta"]["last_date"] == str(CAL[-1].date())
    assert d["evals"]["沪深300"]["short"]["composite"]["ic"]["5"]["blocks"].__len__() == 3
    assert len(txt) < 400_000


def test_report_contains_only_summary_statistics(rep):
    """摘要里不能有逐日原始数据：没有长序列，也没有指数点位 / 收盘价。"""
    r, D = rep
    txt = sr.render_markdown(r, compact=True) + sr.to_json(r)
    px = D["idx_close"]["000300"]
    for v in px.iloc[100:110]:
        assert f"{v:.2f}" not in txt
    assert max(len(line) for line in sr.render_markdown(r, compact=True).splitlines()) < 400


def test_data_coverage_describes_every_input(rep):
    _, D = rep
    cov = sr.data_coverage(D)
    names = set(cov["数据"])
    assert "指数日线 沪深300" in names and "融资买入占比 上证50" in names and "汇率（美元兑人民币）" in names
    assert {f"跨境 {k}" for k in ("kweb_a50", "hsahp", "us10y", "cn10y")} <= names
    row = cov.set_index("数据").loc["指数日线 沪深300"]
    assert row["首日"] == CAL[0].date() and row["末日"] == CAL[-1].date() and row["有效天数"] == N
    empty = sr.data_coverage(dict(D, flow=None, mg={}, rank_tot={}, basis={}, cb_series=None, fx_rate=None, sec_close=None))
    assert (empty.set_index("数据").loc["汇率（美元兑人民币）", "有效天数"]) == 0


def test_data_coverage_labels_lending_as_display_only():
    D = full_D(4)
    g = D["mg"]["沪深300"].copy()
    g["rq_bal"] = 12.0
    g["rq_cov"] = 0.8
    cov = sr.data_coverage(dict(D, mg={"沪深300": g}))
    row = cov[cov["数据"] == "融券余额 沪深300"].iloc[0]
    assert "仅展示，不评分" in row["备注"] and "80%" in row["备注"]


def test_clean_handles_numpy_nan_and_dates():
    out = sr._clean({"a": np.float64("nan"), "b": np.int64(3), "c": [np.inf, 1.5], "d": pd.Timestamp("2024-01-02"), "e": np.bool_(True),
                     "f": pd.DataFrame({"x": [1.0, np.nan]})})
    assert out == {"a": None, "b": 3, "c": [None, 1.5], "d": "2024-01-02", "e": True, "f": [{"x": 1.0}, {"x": None}]}


def test_md_table_empty_and_missing_cells():
    assert sr.md_table([]) == ["（无数据）"]
    assert sr.md_table([{"a": 1, "b": None}]) == ["| a | b |", "|---|---|", "| 1 |  |"]


def test_unknown_index_is_rejected_before_loading_any_data(capsys):
    assert sr.main(["--index", "不存在的指数", "--paste-only"]) == 2
    assert "没有这个指数" in capsys.readouterr().out


# ───────────── 命令行端到端（演示数据，子进程）─────────────
def _run(args, env_extra=None, cwd=ROOT):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", ASHARE_DEMO="1", **(env_extra or {}))
    return subprocess.run([sys.executable, "-W", "ignore", *args], cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", timeout=600)


def test_tail_diagnostics_lists_raw_aggregates_and_flags_frozen_etf_shares(rep):
    _, D = rep
    flow = D["flow"].copy()
    flow.iloc[-5:, flow.columns.get_loc("510300")] = 0.0              # 份额数据停更：这只 ETF 最近 5 天净申购恰好都是 0
    g = D["mg"]["沪深300"].copy()
    g["rq_bal"], g["rq_cov"] = np.linspace(40, 50, len(g)), 1.0
    out = sr.tail_diagnostics(dict(D, flow=flow, mg=dict(D["mg"], **{"沪深300": g})), names=["沪深300"], n=4)
    assert out.startswith("## 排查") and "### 沪深300" in out and "### 上证50" not in out
    assert "**② ETF（1 只）**" in out and "最近 5 个交易日份额完全没变的 ETF：1/1 只（510300）" in out
    assert "近 20 日净申购绝对值最大的 3 只（亿）：510300" in out
    assert "20日净申购/规模" in out and "融券余额(亿)" in out and "融券覆盖" in out
    assert out.count("| 20") >= 8                                         # ETF 表 4 行 + 融资融券表 4 行（日期以 20 开头）
    assert "融券余额：最后一个有值的日期" in out
    empty = sr.tail_diagnostics(dict(D, flow=None, aum=None, mg={}), names=["沪深300"], n=3)
    assert "**② ETF**：没有数据" in empty and "**④ 融资 / 融券**：没有数据" in empty


def test_cli_end_to_end_on_demo_data(tmp_path):
    gen = _run(["make_demo_data.py"])
    assert gen.returncode == 0, gen.stdout + gen.stderr
    out = _run(["score_report.py", "--out", str(tmp_path)])
    assert out.returncode == 0, out.stdout + out.stderr
    assert "可粘贴摘要" in out.stdout and "# 加权评分检验摘要" in out.stdout and "### 0.3 最新评分" in out.stdout
    md, js = sorted(tmp_path.glob("score_report_*.md")), sorted(tmp_path.glob("score_report_*.json"))
    assert len(md) == 1 and len(js) == 1 and md[0].stem == js[0].stem
    assert "## 1. 数据覆盖" in md[0].read_text(encoding="utf-8")
    json.loads(js[0].read_text(encoding="utf-8"))
    only = _run(["score_report.py", "--paste-only", "--index", "沪深300", "--asof", "2026-06-30", "--tail", "5"])
    assert only.returncode == 0, only.stdout + only.stderr
    assert "## 排查：最近 5 个交易日" in only.stdout and "### 沪深300" in only.stdout.split("## 排查")[1]
    assert "截止 2026-06-30" in only.stdout and "上证50" not in only.stdout.split("### 0.3")[1].split("## 1.")[0]
    nolag = _run(["score_report.py", "--paste-only", "--no-lag"])
    assert nolag.returncode == 0 and "未**滞后" in nolag.stdout


def test_cli_refuses_politely_when_there_is_no_data(tmp_path):
    """在一个没有任何行情数据的目录里跑：给出说明，退出码 2，不抛一屏的栈追踪。"""
    work = tmp_path / "proj"
    work.mkdir()
    for f in ROOT.glob("*.py"):
        if not f.name.startswith("test_"):
            (work / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", ASHARE_DAILY_DIR=str(tmp_path / "nodaily"))
    env.pop("ASHARE_DEMO", None)
    p = subprocess.run([sys.executable, "-W", "ignore", "score_report.py", "--paste-only"], cwd=work, env=env, capture_output=True, text=True,
                       encoding="utf-8", timeout=300)
    assert p.returncode == 2, p.stdout + p.stderr
    assert "无法生成报告" in p.stdout and "Traceback" not in p.stderr
