"""Graph nodes + routing functions."""
import json
import logging
import re

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt

from . import analysis, llm, prompts
from .config import (BATCH_SIZE, COUNTRY_CURRENCY, MAX_ANALYSE, MAX_CLARIFY_ROUNDS, MAX_RETRIES,
                     MAX_TOOL_CALLS, MIN_POSTINGS, TARGET_POSTINGS)
from .render import to_markdown
from .schemas import (BatchSkills, BriefNarrative, HiringOutlook, Insight, MarketBrief, ParsedRequest,
                      QA, Recommendations, RunNotes, SalaryBand, SearchPlan)
from .tools import search_jobs

log = logging.getLogger("scout.nodes")
_DEFAULT_QS = ["What specific role or discipline do you mean (e.g. software, civil, mechanical)?",
               "Which city or area, and which country, should we search?"]


def _uid(config: RunnableConfig) -> str:
    return (config.get("configurable") or {}).get("user_id", "default")


# ============ 1. intake (+ clarity assessment) ============
def intake(state, config: RunnableConfig, *, store: BaseStore | None = None):
    prefs = {}
    if store:
        item = store.get(("prefs", _uid(config)), "prefs")
        prefs = item.value if item else {}
    rounds = state.get("clarification_rounds", 0)
    force = rounds >= MAX_CLARIFY_ROUNDS
    try:
        req = llm.structured(ParsedRequest, prompts.intake_messages(state["raw_request"], state.get("qa", []), prefs, force))
    except llm.LLMError as e:
        req = ParsedRequest(role="" if not force else state["raw_request"], is_clear=force, questions=_DEFAULT_QS)
        notes = [f"Request parsing failed ({e}); fell back to defaults."]
    else:
        notes = []
    notes += list(req.assumptions)
    country = (req.country or "").lower()
    # deterministic guardrails on top of the LLM's judgement
    questions = list(req.questions)
    clear = req.is_clear
    if not req.role.strip() or not req.location.strip():
        clear = False
    if country not in COUNTRY_CURRENCY and not force:
        clear = False
        questions.append(f"Which country is '{req.location or 'the location'}' in?")
    if force:   # stop asking; proceed with explicit assumptions
        if not req.role.strip():
            req.role = state["raw_request"]; notes.append(f"Role unclear; used raw request '{state['raw_request']}' as the title.")
        if not req.location.strip() or country not in COUNTRY_CURRENCY:
            country = country if country in COUNTRY_CURRENCY else "us"
            notes.append(f"Location/country unclear after {rounds} clarification rounds; assumed country '{country}'.")
        clear = True
    if not clear and not questions:
        questions = _DEFAULT_QS
    req.country = country
    req.currency = req.currency or prefs.get("currency", "")
    return {"request": req.model_dump(), "is_clear": clear, "pending_questions": questions[:3], "notes": notes}


def route_clarity(state) -> str:                       # routing decision #1
    return "plan_search" if state["is_clear"] else "clarify"


# ============ 2. HITL pause: clarify ============
def clarify(state):
    qs = state["pending_questions"]
    answers = interrupt({"type": "clarify", "questions": qs})   # graph pauses here; resumes with Command(resume=...)
    if isinstance(answers, (list, tuple)) and len(answers) == len(qs):
        pairs = [{"question": q, "answer": str(a).strip() or "(no answer)"} for q, a in zip(qs, answers)]
    else:
        text = " ".join(map(str, answers)) if isinstance(answers, (list, tuple)) else str(answers)
        pairs = [{"question": " / ".join(qs), "answer": text.strip() or "(no answer)"}]
    return {"qa": state.get("qa", []) + pairs, "clarification_rounds": state.get("clarification_rounds", 0) + 1}


# ============ 3. plan ============
def plan_search(state):
    req = state["request"]
    try:
        sp = llm.structured(SearchPlan, prompts.plan_messages(req))
        titles = [t.strip() for t in sp.title_variants if t.strip()][:4]
        days, target, notes = sp.max_days_old, sp.target_postings, []
    except llm.LLMError as e:
        titles, days, target, notes = [], 30, TARGET_POSTINGS, [f"Search planning failed ({e}); used the role as the only title."]
    role = (f"{req['seniority']} {req['role']}".strip() if req.get("seniority") else req["role"])
    titles = titles or [role]
    plan = {"titles": titles, "where": req["location"], "country": req["country"],
            "max_days_old": min(max(days, 7), 90), "target": min(max(target, 20), 300), "distance_km": 0,
            "role": req["role"]}
    return {"plan": plan, "notes": notes}


def route_after_plan(state) -> str:
    return "approve_plan" if state.get("confirm_plan") else "fetch"


def approve_plan(state):
    """Optional 2nd pause: user approves or edits the search plan."""
    resp = interrupt({"type": "approve_plan", "plan": state["plan"]})
    plan = dict(state["plan"])
    if isinstance(resp, dict):
        if resp.get("titles"): plan["titles"] = [str(t) for t in resp["titles"]][:4]
        if resp.get("max_days_old"): plan["max_days_old"] = int(resp["max_days_old"])
    elif isinstance(resp, str) and resp.strip().lower() not in ("", "y", "yes", "ok", "approve", "approved"):
        plan["titles"] = [t.strip() for t in resp.split(",") if t.strip()][:4]
    return {"plan": plan, "notes": ["Search plan reviewed by the user."] if plan != state["plan"] else []}


# ============ 4. fetch (model decides tool calls) ============
def fetch(state):
    plan = state["plan"]
    errors, new = [], []
    try:
        calls = llm.plan_tool_calls(prompts.fetch_messages(plan), [search_jobs])
    except llm.LLMError as e:
        calls, errors = [], [f"Tool planning failed: {e}"]
    calls = [c for c in calls if c["name"] == "search_jobs"][:MAX_TOOL_CALLS]
    if not calls:    # model made no usable call -> deterministic fallback from the plan
        calls = [{"name": "search_jobs", "args": {"what": t}} for t in plan["titles"]]
    for c in calls:
        args = dict(c["args"])
        # trust boundary: the model chooses *what* and *how many pages*; location params come from the plan
        args.update(where=plan["where"], country=plan["country"], max_days_old=plan["max_days_old"],
                    distance_km=plan["distance_km"])
        args.setdefault("pages", 2); args["pages"] = min(int(args["pages"]), 5)
        if not str(args.get("what", "")).strip():
            continue
        try:
            res = json.loads(search_jobs.invoke(args))
        except Exception as e:
            errors.append(f"search '{args.get('what')}' crashed: {e}"); continue
        new += res.get("postings", [])
        if res.get("error"):
            errors.append(f"search '{args.get('what')}': {res['error']}")
    merged = analysis.dedupe(state.get("postings", []) + new)
    patterns = [plan["role"]] + plan["titles"]
    relevant = sum(analysis.is_relevant(p, patterns) for p in merged)
    return {"postings": merged, "relevant_count": relevant, "errors": errors,
            "notes": [f"Fetch round {state.get('retries', 0) + 1}: {len(new)} raw postings, {len(merged)} unique, {relevant} relevant."]}


def route_enough(state) -> str:                         # routing decision #2
    if state["relevant_count"] >= MIN_POSTINGS or state.get("retries", 0) >= MAX_RETRIES:
        return "prepare_analysis"
    return "broaden"


def broaden(state):
    n = state.get("retries", 0) + 1
    p = dict(state["plan"])
    p["max_days_old"] = min(p["max_days_old"] * 2, 90)
    p["distance_km"] = 50 if n == 1 else 100
    if n == 2 and p["role"] not in p["titles"]:
        p["titles"] = p["titles"] + [p["role"]]
    return {"plan": p, "retries": n,
            "notes": [f"Only {state['relevant_count']} relevant postings; broadened search (attempt {n}/{MAX_RETRIES}): "
                      f"last {p['max_days_old']} days, {p['distance_km']} km radius."]}


# ============ 5. analysis: map (Send) -> reduce ============
def prepare_analysis(state):
    plan = state["plan"]
    patterns = [plan["role"]] + plan["titles"]
    rel = [p for p in state.get("postings", []) if analysis.is_relevant(p, patterns)]
    rel.sort(key=lambda p: p.get("created", ""), reverse=True)
    notes = []
    if len(rel) > MAX_ANALYSE:
        notes.append(f"{len(rel)} relevant postings; analysed the {MAX_ANALYSE} most recent for skills.")
    if state.get("retries", 0) and len(rel) < MIN_POSTINGS:
        notes.append(f"Continued with only {len(rel)} relevant postings after {state['retries']} broadening attempts; treat results as directional.")
    return {"analysis_set": rel[:MAX_ANALYSE], "notes": notes}


def dispatch(state):
    aset = state["analysis_set"]
    if not aset:
        return "merge_stats"
    return [Send("analyse_batch", {"batch": aset[i:i + BATCH_SIZE], "idx": i // BATCH_SIZE})
            for i in range(0, len(aset), BATCH_SIZE)]


def analyse_batch(payload: dict):
    batch, idx = payload["batch"], payload["idx"]
    try:
        out = llm.structured(BatchSkills, prompts.skills_messages(batch))
        valid = {p["id"] for p in batch}
        items = {x.id: x.skills for x in out.postings if x.id in valid}   # drop hallucinated ids
        return {"batch_results": [{"idx": idx, "ok": True, "items": items}],
                "notes": [f"Batch {idx}: skills extracted for {len(items)}/{len(batch)} postings."] if len(items) < len(batch) else []}
    except llm.LLMError as e:
        return {"batch_results": [{"idx": idx, "ok": False, "items": {}}],
                "errors": [f"Skill analysis batch {idx} failed: {e}"]}


def merge_stats(state):
    plan = state["plan"]
    stats = analysis.compute_stats(state.get("analysis_set", []), len(state.get("postings", [])),
                                   state.get("batch_results", []), plan["country"])
    return {"stats": stats}


# ============ 6. brief ============
def _fm(x, cur): return f"{cur} {x:,.0f}"


def _facts(state, stats) -> str:
    s, d, k, req = stats["salary"], stats["demand"], stats["skills"], state["request"]
    L = [f"Role: {req['role']}; Location: {req['location']}",
         f"Relevant postings: {stats['n_relevant']} (unique fetched: {stats['n_fetched']}; search retries: {state.get('retries', 0)})"]
    if d["median_age_days"] is not None:
        L.append(f"Median posting age: {d['median_age_days']:g} days; {round(d['share_last_7_days'] * 100)}% posted in last 7 days")
    L.append("Top employers: " + (", ".join(f"{c} ({v} postings)" for c, v in d["top_employers"]) or "n/a"))
    L.append(f"Pay disclosed in {s['n_disclosed']} postings ({round(s['share_disclosed'] * 100)}%)")
    if s["median"]:
        L.append(f"Annual pay ({s['currency']}): median {s['median']:,}; middle 50% {s['p25']:,} to {s['p75']:,}")
    L.append("Top skills: " + (", ".join(f"{x['skill']} ({x['count']} postings, {round(x['share'] * 100)}%)" for x in k["top"][:8]) or "n/a"))
    return "\n".join(L)


def _numbers_trace(text: str, facts: str) -> bool:
    norm = lambda t: set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d)", "", t)))
    return norm(text) <= norm(facts)


def write_brief(state, config: RunnableConfig, *, store: BaseStore | None = None):
    stats, req = state["stats"], state["request"]
    degraded = state.get("retries", 0) > 0 or stats["skills"]["failed_batches"] > 0
    insights = analysis.build_insights(stats, degraded)
    facts = _facts(state, stats)
    notes = list(dict.fromkeys(state.get("notes", [])))
    errors = list(state.get("errors", []))
    n = stats["n_relevant"]

    narrative = None
    if n:
        try:
            narrative = llm.structured(BriefNarrative, prompts.brief_messages(facts))
            if not _numbers_trace(narrative.summary + " " + narrative.outlook_reason, facts):
                notes.append("LLM narrative contained numbers not in the computed facts; replaced with a templated summary.")
                narrative.summary = (f"{n} relevant postings were found for {req['role']} in {req['location']}; "
                                     f"see the insights below for pay, skills and employers.")
                narrative.outlook_reason = narrative.outlook_reason if _numbers_trace(narrative.outlook_reason, facts) else "See insights."
        except llm.LLMError as e:
            errors.append(f"Brief narrative failed: {e}")
    if narrative:
        title, summary, rating, reason = narrative.recommended_title or req["role"], narrative.summary, narrative.outlook, narrative.outlook_reason
    elif n:
        rating, reason = analysis.fallback_outlook(stats)
        title, summary = req["role"], f"{n} relevant postings found for {req['role']} in {req['location']}."
    else:
        rating, reason = "Competitive", "No relevant postings could be retrieved, so no evidence-based rating is possible (placeholder)."
        title = req["role"]
        summary = (f"No relevant postings were found for {req['role']} in {req['location']}. "
                   "The search was broadened and still returned too little data to analyse.")
        insights = []

    s, band, note = stats["salary"], None, ""
    if s["n_disclosed"] >= 5 and s["median"]:
        band = SalaryBand(low=s["p25"], median=s["median"], high=s["p75"], currency=s["currency"], based_on_postings=s["n_disclosed"])
    else:
        note = f"Too few postings disclose pay ({s['n_disclosed']}) to recommend a salary band."
    if req.get("currency") and req["currency"] != s["currency"]:
        notes.append(f"User asked for {req['currency']} but no FX conversion is applied; figures are in {s['currency']}.")

    brief = MarketBrief(
        role=req["role"], location=req["location"], summary=summary,
        insights=[Insight(**i) for i in insights],
        recommendations=Recommendations(job_title=title, salary_band=band, salary_note=note,
                                        top_skills=[x["skill"] for x in stats["skills"]["top"][:8]]),
        hiring_outlook=HiringOutlook(rating=rating, reason=reason),
        run_notes=RunNotes(questions_and_answers=[QA(**x) for x in state.get("qa", [])],
                           postings_fetched=stats["n_fetched"], postings_relevant=n,
                           postings_analysed_for_skills=stats["skills"]["n_postings_analysed"],
                           search_retries_used=state.get("retries", 0), assumptions=notes, errors=errors))
    if store and req.get("currency"):
        store.put(("prefs", _uid(config)), "prefs", {"currency": req["currency"]})
    return {"brief": brief.model_dump(), "markdown": to_markdown(brief)}
