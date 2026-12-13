import json
import pytest
from langgraph.types import Command

from scout import analysis, demo, llm, runner, tools
from scout.graph import build_graph
from scout.schemas import MarketBrief


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    demo.install()
    yield


def go(raw, answers=None, totals=None, **kw):
    if totals is not None:
        tools._http_get = demo.make_http(totals)
    given = []
    def ans(p):
        given.append(p)
        return answers.pop(0) if answers else "whatever"
    state, seen = runner.run(raw, ans, **kw)
    return state, seen


def test_clear_request_skips_pause():
    s, seen = go("Data Analyst, Bangalore")
    assert seen == []
    b = MarketBrief.model_validate(s["brief"])           # schema-valid
    assert b.run_notes.postings_relevant >= 15 and b.hiring_outlook.rating in ("Favourable", "Competitive", "Hard to fill")
    assert all(i.confidence in ("High", "Medium", "Low") and i.postings_count > 0 for i in b.insights)
    assert "PostgreSQL" in b.recommendations.top_skills and "Postgres" not in b.recommendations.top_skills  # alias merge


def test_ambiguous_request_pauses_and_resumes_same_thread():
    g = build_graph()
    cfg = {"configurable": {"thread_id": "t1"}}
    r = g.invoke({"raw_request": "Engineer, Texas"}, cfg)
    assert r["__interrupt__"][0].value["type"] == "clarify"
    assert 1 <= len(r["__interrupt__"][0].value["questions"]) <= 3
    assert g.get_state(cfg).next == ("clarify",)         # paused, checkpointed
    r = g.invoke(Command(resume=["software engineering", "Houston"]), cfg)
    assert "__interrupt__" not in r
    assert r["brief"]["role"] == "Software Engineer" and r["brief"]["location"] == "Houston"
    assert len(r["brief"]["run_notes"]["questions_and_answers"]) == 2


def test_vague_answers_do_not_loop_forever():
    s, seen = go("Engineer, Texas", answers=["dunno", "idk", "no idea", "?", "x", "y"])
    assert len(seen) <= 2                                  # MAX_CLARIFY_ROUNDS
    assert s["brief"]["run_notes"]["assumptions"]          # assumptions recorded


def test_few_postings_broadens_at_most_twice_and_says_so():
    s, _ = go("Data Analyst, Tinyville", totals={"tinyville": 1})
    assert s["retries"] == 2
    notes = " ".join(s["brief"]["run_notes"]["assumptions"])
    assert "broadened" in notes and "directional" in notes


def test_zero_postings_gives_graceful_brief():
    s, _ = go("Data Analyst, Tinyville", totals={"tinyville": 0})
    assert s["brief"]["insights"] == [] and "No relevant postings" in s["brief"]["summary"]


def test_over_200_postings_uses_parallel_batches():
    s, _ = go("Data Analyst, Bigcity", totals={"bigcity": 900})
    ok = [b for b in s["batch_results"] if b["ok"]]
    assert len(ok) >= 5                                     # 250 unique postings / 50 per batch = 5 parallel Sends
    assert s["brief"]["run_notes"]["postings_analysed_for_skills"] > 200


def test_api_failures_do_not_crash(monkeypatch):
    class R:
        status_code = 429; headers = {}; text = ""
        def json(self): return {}
    tools._http_get = lambda u, p: R()
    s, _ = runner.run("Data Analyst, Bangalore", lambda p: "x")
    assert s["brief"]["run_notes"]["errors"] and "No relevant postings" in s["brief"]["summary"]


def test_timeout_then_recovery():
    import requests
    good, calls = demo.make_http(), {"n": 0}
    def flaky(u, p):
        calls["n"] += 1
        if calls["n"] <= 2: raise requests.Timeout()
        return good(u, p)
    tools._http_get = flaky
    s, _ = runner.run("Data Analyst, Bangalore", lambda p: "x")
    assert s["brief"]["run_notes"]["postings_relevant"] > 0


def test_missing_keys_reported(monkeypatch):
    monkeypatch.delenv("ADZUNA_APP_ID"); monkeypatch.delenv("ADZUNA_APP_KEY")
    s, _ = runner.run("Data Analyst, Bangalore", lambda p: "x")
    assert any("ADZUNA" in e for e in s["brief"]["run_notes"]["errors"])


def test_llm_failure_falls_back(monkeypatch):
    real = demo.fake_structured
    def boom(schema, messages, attempts=2):
        if schema.__name__ == "BriefNarrative":
            raise llm.LLMError("bad json")
        return real(schema, messages)
    llm.structured = boom
    s, _ = runner.run("Data Analyst, Bangalore", lambda p: "x")
    assert "heuristic fallback" in s["brief"]["hiring_outlook"]["reason"]
    assert s["brief"]["run_notes"]["errors"]


def test_failed_skill_batch_is_isolated():
    real = demo.fake_structured
    def flaky(schema, messages, attempts=2):
        if schema.__name__ == "BatchSkills":
            raise llm.LLMError("malformed")
        return real(schema, messages)
    llm.structured = flaky
    s, _ = runner.run("Data Analyst, Bangalore", lambda p: "x")
    assert s["stats"]["skills"]["failed_batches"] > 0
    assert s["brief"]["recommendations"]["top_skills"] == []


def test_hallucinated_numbers_are_replaced():
    real = demo.fake_structured
    def liar(schema, messages, attempts=2):
        r = real(schema, messages)
        if schema.__name__ == "BriefNarrative":
            r.summary = "Salaries are up 47% year over year."
        return r
    llm.structured = liar
    s, _ = runner.run("Data Analyst, Bangalore", lambda p: "x")
    assert "47" not in s["brief"]["summary"]


def test_plan_approval_second_pause():
    s, seen = go("Data Analyst, Bangalore", answers=["BI Analyst, Data Analyst"], confirm_plan=True)
    assert seen[0]["type"] == "approve_plan"
    assert s["plan"]["titles"] == ["BI Analyst", "Data Analyst"]


def test_long_term_memory_currency():
    g = build_graph()
    runner.run("Data Analyst, Bangalore | INR", lambda p: "x", graph=g, user_id="u1")
    item = g.store.get(("prefs", "u1"), "prefs")
    assert item and item.value["currency"] == "INR"


# ---------- pure-function checks ----------
def test_salary_normalisation():
    assert analysis.normalise_salary({"salary_min": 50, "salary_max": 60}, "USD")[1] == "hourly_converted"
    assert analysis.normalise_salary({"salary_min": 90000, "salary_max": 110000}, "USD") == (100000, "annual")
    assert analysis.normalise_salary({"salary_min": 90000, "salary_max": 110000, "salary_predicted": True}, "USD")[0] is None
    assert analysis.normalise_salary({"salary_min": 5000, "salary_max": 5000}, "INR")[1] == "ambiguous"
    assert analysis.normalise_salary({}, "USD")[1] == "none"


def test_skills_counted_once_per_posting_and_merged():
    br = [{"ok": True, "items": {"1": ["Postgres", "PostgreSQL", "postgresql"], "2": ["PostgreSQL", "JS"], "3": ["javascript"]}}]
    c, n = analysis.count_skills(br)
    assert c["PostgreSQL"] == 2 and c["JavaScript"] == 2 and n == 3


def test_dedupe_by_id_and_by_title_company_location():
    ps = [{"id": "1", "title": "A", "company": "X", "location": "L"}, {"id": "1", "title": "B", "company": "Y", "location": "L"},
          {"id": "2", "title": "a ", "company": "x", "location": "l"}, {"id": "3", "title": "C", "company": "X", "location": "L"}]
    assert len(analysis.dedupe(ps)) == 2


def test_confidence_thresholds():
    assert analysis.confidence_for(30) == "High" and analysis.confidence_for(10) == "Medium" and analysis.confidence_for(9) == "Low"
    assert analysis.confidence_for(40, spread=0.9) == "Medium" and analysis.confidence_for(40, degraded=True) == "Medium"
