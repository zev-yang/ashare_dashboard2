"""python -m pytest test_ai_debate.py -q （全部使用假模型，不联网）"""
import json

import pytest

import ai_debate as ad
import config


def reply(short, medium="neutral", conf=60):
    return "text\n```json\n" + json.dumps({"short_term": {"direction": short, "confidence": conf},
                                            "medium_term": {"direction": medium, "confidence": conf}}) + "\n```"


@pytest.fixture(autouse=True)
def tmp_root(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path)


AGENTS = {n: ("m", "SECRET-" + n) for n in ("DeepSeek", "Kimi", "Qwen")}


def test_parse_verdict_rejects_bad_input():
    assert ad.parse_verdict("no json") is None
    assert ad.parse_verdict(reply("up")) is None
    assert ad.parse_verdict(reply("bullish", conf=150)) is None
    assert ad.parse_verdict(reply("bullish"))["short_term"]["direction"] == "bullish"


def test_tally_needs_strict_majority():
    v = lambda d: ad.parse_verdict(reply(d))  # noqa
    assert ad.tally({"a": v("bullish"), "b": v("bullish"), "c": v("bearish")}, "short_term")["result"] == "bullish"
    assert ad.tally({"a": v("bullish"), "b": v("bearish")}, "short_term")["result"] == "no_consensus"
    assert ad.tally({"a": v("bullish"), "b": None}, "short_term")["result"] == "insufficient"


def test_full_flow_isolation_revision_and_no_key_saved():
    calls = []

    def fake(name, model, key, system, user):
        calls.append((name, user))
        assert ad.RISK_STATEMENT in system
        if "moderator" in user:
            return "summary"
        if "DEBATE ROUND" in user:
            return reply("bearish")
        return f"first-{name} " + reply("bullish")

    s = ad.run_debate(AGENTS, "tpl", "data", "沪深300", "Kimi", caller=fake)
    for name, user in calls[:3]:
        assert "<report analyst" not in user          # 第一轮互相看不到
    assert s["tally"]["short_term"]["result"] == "bearish" and s["complete"]
    saved = ad.list_sessions()[0].read_text(encoding="utf-8")
    assert "SECRET" not in saved
    assert "bearish" in ad.conclusions_csv() and "summary" in ad.to_markdown(s)


def test_failures_are_tolerated():
    def fake(name, model, key, system, user):
        if name == "Qwen" or (name == "Kimi" and "DEBATE ROUND" in user):
            raise RuntimeError("boom")
        return "summary" if "moderator" in user else reply("bullish")

    s = ad.run_debate(AGENTS, "tpl", "data", "t", "Qwen", caller=fake)
    assert s["carried_from_round1"] == ["Kimi"] and s["moderator"] != "Qwen"
    assert s["tally"]["short_term"]["result"] == "bullish"


def test_stops_when_only_one_model_answers():
    def fake(name, *a):
        if name != "Kimi":
            raise RuntimeError("down")
        return reply("bullish")

    s = ad.run_debate(AGENTS, "tpl", "data", "t", "Kimi", caller=fake)
    assert s["tally"] == {} and s["round2"] == {}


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
