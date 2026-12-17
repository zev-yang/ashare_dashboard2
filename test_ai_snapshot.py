"""AI 快照里的「加权评分」部分：用演示数据（随机数）真跑一遍，检查结构、和页面同源的数字，以及出错时不拖垮整份快照。

运行：  python -m pytest test_ai_snapshot.py -q
会重新生成 data_demo/（只写演示目录）。不要和其它用 data_demo/ 的测试同时跑。
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent

CODE = r'''
import json
import pandas as pd
import ai_snapshot
import score_inputs as si

text, missing = ai_snapshot.build()
snap = json.loads(text)
asof = pd.Timestamp(snap["as_of"])
res = si.score_all(si.build_data(asof=asof), asof=asof, lag_t1=False)
direct = {nm: {h: float(r.latest(h, asof)["composite"]) for h in ("short", "mid")} for nm, r in res.items()}

real = si.build_data
def boom(*a, **k):
    raise ValueError("boom")
si.build_data = boom
text2, missing2 = ai_snapshot.build()
snap2 = json.loads(text2)
print("@@" + json.dumps({"snap": snap, "missing": missing, "direct": direct,
                         "snap2_keys": list(snap2), "missing2": missing2}, ensure_ascii=False))
'''


def _run(args, **kw):
    env = dict(os.environ, ASHARE_DEMO="1", PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, "-W", "ignore", *args], cwd=ROOT, env=env, capture_output=True, text=True,
                          encoding="utf-8", timeout=900, **kw)


@pytest.fixture(scope="module")
def out():
    gen = _run(["make_demo_data.py"])
    assert gen.returncode == 0, gen.stdout + gen.stderr
    p = _run(["-c", CODE])
    assert p.returncode == 0, p.stdout + p.stderr
    return json.loads(p.stdout.split("@@", 1)[1])


def test_snapshot_carries_weighted_score_next_to_the_old_overview(out):
    snap = out["snap"]
    keys = list(snap)
    assert keys.index("overview") + 1 == keys.index("weighted_score") < keys.index("indices")
    ws = snap["weighted_score"]
    assert set(ws) == {"how_to_read", "horizons", "weights(%)", "summary", "indices"}
    assert any("NOT the +1/-1 table" in t for t in ws["how_to_read"])
    assert any("not fitted" in t and "did not beat equal weights" in t and "not as a forecast" in t for t in ws["how_to_read"])
    assert set(ws["horizons"]) == {"short", "mid"} and "5–10" in ws["horizons"]["short"] and "10–30" in ws["horizons"]["mid"]
    for h, w in ws["weights(%)"].items():
        assert sum(w.values()) == pytest.approx(100.0, abs=0.01) and len(w) == 7
    assert "加权评分" not in " ".join(out["missing"])


def test_summary_rows_match_the_scoring_code_and_old_score_sits_beside_them(out):
    t = out["snap"]["weighted_score"]["summary"]
    cols = t["columns"]
    rows = [dict(zip(cols, r)) for r in t["rows"]]
    assert [(r["index"], r["horizon"]) for r in rows] == [(i, h) for i in ("沪深300", "上证50", "中证500", "中证1000") for h in ("short", "mid")]
    for r in rows:
        assert r["composite(-100..100)"] == pytest.approx(out["direct"][r["index"]][r["horizon"]], abs=1e-3)
        assert 0 <= r["data_coverage(%)"] <= 100 and 0 <= r["weight_agreement(%)"] <= 100
        assert r["old_pm1_average"] is not None and r["old_verdict"]       # 旧的 ±1 平均并排给出
        assert r["verdict"]


def test_factor_tables_have_the_right_factors_and_contributions_add_up(out):
    idx = out["snap"]["weighted_score"]["indices"]
    for h in ("short", "mid"):
        hs = idx["沪深300"][h]
        fcols = hs["factors"]["columns"]
        rows = [dict(zip(fcols, r)) for r in hs["factors"]["rows"]]
        assert [r["factor"][0] for r in rows] == list("①②③④⑤⑥⑦")
        assert sum(r["weight(%)"] for r in rows) == pytest.approx(100.0, abs=0.01)
        assert all(r["indicators"] for r in rows)                           # 每个因子带着原始数值，模型才能发现离谱的数
        hist = hs["composite_last_10d"]["rows"]
        assert len(hist) == 10 and hist[-1][1] == pytest.approx(out["direct"]["沪深300"][h], abs=1e-3)
        sse = [r[0][0] for r in idx["上证50"][h]["factors"]["rows"]]
        assert sse == list("②③④⑤⑦")                                        # 上证50 不计 ①⑥


def test_a_failure_in_the_score_leaves_the_rest_of_the_snapshot_and_says_so(out):
    assert "weighted_score" not in out["snap2_keys"] and "overview" in out["snap2_keys"] and "indices" in out["snap2_keys"]
    assert any(m.startswith("加权评分") and "boom" in m for m in out["missing2"])
