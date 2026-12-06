"""python -m pytest test_ai_debate.py -q （全部使用假模型，不联网）"""
import json
import time

import pytest

import ai_debate as ad
import config

INDICES = list(config.INDEXES)


def view(direction, conf=60):
    return {"short_term": {"direction": direction, "confidence": conf},
            "medium_term": {"direction": "neutral", "confidence": conf}}


def reply(short, by_index=None, conf=60):
    body = {"overall": view(short, conf)}
    if by_index:
        body["indices"] = {k: view(v, conf) for k, v in by_index.items()}
    return "text\n```json\n" + json.dumps(body, ensure_ascii=False) + "\n```"


@pytest.fixture(autouse=True)
def tmp_root(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path)
    ad._JOBS.clear()


AGENTS = {n: ("m", "SECRET-" + n) for n in ("DeepSeek", "Kimi", "Qwen")}


def test_parse_verdict_overall_indices_and_aliases():
    assert ad.parse_verdict("no json") is None
    assert ad.parse_verdict(reply("up")) is None
    assert ad.parse_verdict(reply("bullish", conf=150)) is None
    v = ad.parse_verdict(reply("bullish", {"CSI 300": "bearish", "000016": "neutral", "中证1000指数": "bullish",
                                           "nonsense": "bullish"}))
    assert v["short_term"] == {"direction": "bullish", "confidence": 60}
    assert {k: x["short_term"]["direction"] for k, x in v["indices"].items()} == {
        "沪深300": "bearish", "上证50": "neutral", "中证1000": "bullish"}
    flat = ad.parse_verdict("```json\n" + json.dumps(view("bearish")) + "\n```")
    assert flat["short_term"]["direction"] == "bearish" and flat["indices"] == {}
    bare = '```JSON\n{"overall": %s, "indices": {"沪深300": {"short_term": "bullish", "medium_term": "bearish"}}}\n```'
    assert ad.parse_verdict(bare % json.dumps(view("neutral")))["indices"]["沪深300"]["medium_term"] == {
        "direction": "bearish", "confidence": None}


def test_protocol_example_is_not_a_valid_vote():
    assert ad.parse_verdict(ad.verdict_protocol(INDICES)) is None
    assert all(n in ad.verdict_protocol(INDICES) for n in INDICES)


def test_tally_needs_strict_majority():
    v = lambda d: ad.parse_verdict(reply(d))  # noqa
    assert ad.tally({"a": v("bullish"), "b": v("bullish"), "c": v("bearish")}, "short_term")["result"] == "bullish"
    assert ad.tally({"a": v("bullish"), "b": v("bearish")}, "short_term")["result"] == "no_consensus"
    assert ad.tally({"a": v("bullish"), "b": None}, "short_term")["result"] == "insufficient"


def test_full_flow_joint_indices_revision_and_no_key_saved():
    calls, stages = [], []

    def fake(name, model, key, system, user):
        calls.append((name, user))
        assert ad.RISK_STATEMENT in system and "TOGETHER" in system
        if "moderator" in user:
            return "summary"
        if "DEBATE ROUND" in user:
            return reply("bearish", {n: ("bullish" if n == "中证1000" else "bearish") for n in INDICES})
        return f"first-{name} " + reply("bullish")

    data = '{\n "as_of": "2026-12-03"\n}'
    s = ad.run_debate(AGENTS, "tpl", data, ad.JOINT_TARGET, "Kimi", caller=fake,
                      on_update=lambda x: stages.append((len(x["round1"]), len(x["round2"]), x["complete"])))
    for name, user in calls[:3]:
        assert "<report analyst" not in user          # 第一轮互相看不到
    assert s["tally"]["short_term"]["result"] == "bearish" and s["complete"]
    assert list(s["index_tally"]) == INDICES
    assert s["index_tally"]["中证1000"]["short_term"]["result"] == "bullish"
    assert s["index_tally"]["沪深300"]["short_term"]["result"] == "bearish"
    assert stages == [(3, 0, False), (3, 3, False), (3, 3, True)]
    saved = ad.list_sessions()[0].read_text(encoding="utf-8")
    assert "SECRET" not in saved and s["data_as_of"] == "2026-12-03"
    header, row = ad.conclusions_csv().splitlines()[:2]
    assert header.endswith("中证1000_short_term,中证1000_medium_term") and "2026-12-03" in row
    assert "| 中证1000 | bullish |" in ad.to_markdown(s) and "summary" in ad.to_markdown(s)


def test_failures_are_tolerated_and_errors_hide_keys():
    def fake(name, model, key, system, user):
        if name == "Qwen" or (name == "Kimi" and "DEBATE ROUND" in user):
            raise RuntimeError(f"boom {key}")
        return "summary" if "moderator" in user else reply("bullish")

    s = ad.run_debate(AGENTS, "tpl", "data", "t", "Qwen", caller=fake)
    assert s["carried_from_round1"] == ["Kimi"] and s["moderator"] != "Qwen"
    assert s["tally"]["short_term"]["result"] == "bullish"
    assert s["index_tally"]["沪深300"]["short_term"]["result"] == "insufficient"
    assert "SECRET" not in ad.list_sessions()[0].read_text(encoding="utf-8")


def test_stops_when_only_one_model_answers():
    def fake(name, *a):
        if name != "Kimi":
            raise RuntimeError("down")
        return reply("bullish")

    s = ad.run_debate(AGENTS, "tpl", "data", "t", "Kimi", caller=fake)
    assert s["tally"] == {} and s["round2"] == {}


def wait(job):
    for _ in range(500):
        if job.done:
            return
        time.sleep(0.01)
    raise AssertionError("job did not finish")


def test_background_job_runs_once_at_a_time_and_keeps_result():
    import threading
    release = threading.Event()

    def fake(name, model, key, system, user):
        release.wait(5)
        return "summary" if "moderator" in user else reply("neutral")

    job = ad.start_job(AGENTS, "tpl", "data", "t", "Kimi", caller=fake)
    assert ad.running_job() is job and not job.done
    with pytest.raises(RuntimeError):
        ad.start_job(AGENTS, "tpl", "data", "t", "Kimi", caller=fake)
    release.set()
    wait(job)
    assert ad.running_job() is None and job.error is None and job.session["complete"]
    assert ad.load_session(ad.session_path(job.session_id))["id"] == job.session_id
    assert ad.get_job(job.session_id) is job


def test_background_job_reports_errors():
    def broken(*a):
        raise RuntimeError("down")

    job = ad.start_job(AGENTS, "tpl", "data", "t", "Kimi", caller=broken)
    wait(job)
    assert job.session["tally"] == {} and job.session["errors"]["round1"]
    with pytest.raises(ValueError):
        ad.start_job({}, "tpl", "data", "t", "Kimi")


def test_draft_keeps_page_content_but_never_keys():
    d = ad.load_draft()
    assert d["data"] == "" and d["picked"] is None and d["template"] is None
    d.update(data="{...}", picked=["Kimi"], models={"Kimi": "x"}, template=ad.load_template(),
             keys={"Kimi": "SECRET"}, view_id="abc")
    ad.save_draft(d)
    text = (ad.root() / "draft.json").read_text(encoding="utf-8")
    assert "SECRET" not in text
    again = ad.load_draft()
    assert again["data"] == "{...}" and again["picked"] == ["Kimi"] and again["template"] is None
    (ad.root() / "draft.json").write_text("not json", encoding="utf-8")
    assert ad.load_draft()["data"] == ""


def test_session_path_rejects_odd_ids():
    assert ad.session_path("../x") is None and ad.session_path("") is None and ad.session_path(None) is None


def test_http_call_and_key_redaction(monkeypatch):
    seen = {}

    class R:
        status_code = 401
        text = "bad key SECRET"

    def post(url, **kw):
        seen.update(url=url, **kw)
        return R()

    monkeypatch.setattr(ad.requests, "post", post)
    with pytest.raises(RuntimeError) as e:
        ad.call_model("DeepSeek", "m", "SECRET", "s", "u")
    assert "SECRET" not in str(e.value)
    assert seen["url"] == "https://api.deepseek.com/chat/completions" and seen["allow_redirects"] is False
