"""Offline demo/test harness: a rule-based stand-in for the LLM and a synthetic Adzuna API.

It exists so the *graph logic* (routing, pause/resume, retries, Send fan-out, stats) can be
verified without API keys. It is NOT used in real runs. Output from it is synthetic.
"""
import ast
import os
import random
import re
from datetime import datetime, timedelta, timezone

from . import llm, tools
# Save the original live functions before demo mode patches them.
_REAL_STRUCTURED = llm.structured
_REAL_PLAN_TOOL_CALLS = llm.plan_tool_calls
_REAL_HTTP_GET = tools._http_get


def restore():
    """Restore the real LLM and HTTP functions."""
    llm.structured = _REAL_STRUCTURED
    llm.plan_tool_calls = _REAL_PLAN_TOOL_CALLS
    tools._http_get = _REAL_HTTP_GET
from .schemas import (BatchSkills, BriefNarrative, ParsedRequest, PostingSkills, SearchPlan)

CITY_COUNTRY = {"bangalore": "in", "bengaluru": "in", "mumbai": "in", "delhi": "in", "hyderabad": "in",
                "texas": "us", "houston": "us", "austin": "us", "dallas": "us", "seattle": "us", "london": "gb",
                "tinyville": "us", "bigcity": "us"}
GENERIC_ROLES = {"engineer", "manager", "developer", "analyst"}
VOCAB = ["Python", "SQL", "Excel", "Power BI", "Tableau", "Postgres", "PostgreSQL", "JS", "JavaScript",
         "Docker", "AWS", "Kubernetes", "React", "Java", "Statistics"]


def _text(messages) -> str:
    return "\n".join(m.content for m in messages)


def fake_structured(schema, messages, attempts=2):
    t = _text(messages)
    if schema is ParsedRequest:
        raw = re.search(r"RAW REQUEST: (.*)", t).group(1).split(" | ")[0]
        answers = " ".join(re.findall(r"^A: (.*)$", t, re.M)).lower()
        role, _, loc = [x.strip() for x in raw.partition(",")]
        loc_l = loc.lower()
        qs = []
        if role.lower() in GENERIC_ROLES:
            kind = next((k for k in ("software", "civil", "mechanical", "data") if k in answers), None)
            if kind:
                role = f"{kind.title()} {role}"
            else:
                qs.append(f"'{role}' covers many disciplines. Which one (software, civil, mechanical...)?")
        if loc_l in ("texas",):
            city = next((c for c in ("houston", "austin", "dallas") if c in answers), None)
            if city:
                loc, loc_l = city.title(), city
            elif "whole" in answers or "state" in answers:
                pass
            else:
                qs.append("Should we search the whole of Texas or a specific city (Houston, Austin, Dallas)?")
        country = next((c for k, c in CITY_COUNTRY.items() if k in loc_l), "")
        return ParsedRequest(role=role, location=loc, country=country, is_clear=not qs, questions=qs,
                             currency="INR" if "inr" in t.lower() else "",
                             assumptions=["(demo) parsed with rule-based stand-in"] if not qs else [])
    if schema is SearchPlan:
        role = re.search(r"'role': '([^']*)'", t) or re.search(r"role=([^,]*)", t)
        r = re.search(r"'role': '([^']+)'", t).group(1)
        return SearchPlan(title_variants=[r, f"Senior {r}"], max_days_old=30, target_postings=100)
    if schema is BatchSkills:
        out = []
        for m in re.finditer(r"ID: (\S+)\nTITLE: .*\nTEXT: (.*)", t):
            found = [v for v in VOCAB if re.search(rf"\b{re.escape(v)}\b", m.group(2))]
            out.append(PostingSkills(id=m.group(1), skills=found))
        return BatchSkills(postings=out)
    if schema is BriefNarrative:
        n = int(re.search(r"Relevant postings: (\d+)", t).group(1))
        role = re.search(r"Role: ([^;]*);", t).group(1)
        rating = "Competitive" if n >= 60 else "Favourable"
        return BriefNarrative(summary=f"{n} relevant postings were found for {role}. Pay and skills are summarised below.",
                              recommended_title=role, outlook=rating,
                              outlook_reason=f"{n} open postings observed (demand only; no supply data).")
    raise ValueError(schema)


def fake_plan_tool_calls(messages, tools_):
    plan = ast.literal_eval(re.search(r"SEARCH PLAN: (\{.*\})", _text(messages)).group(1))
    return [{"name": "search_jobs", "args": {"what": ti, "where": "x", "pages": 5}} for ti in plan["titles"]]


class _Resp:
    def __init__(self, status, data): self.status_code, self._d, self.headers, self.text = status, data, {}, ""
    def json(self): return self._d


def make_http(totals: dict | None = None):
    """Synthetic Adzuna. `totals` maps a lower-case `where` -> number of postings available."""
    totals = totals or {}
    def fake_http_get(url, params):
        country = re.search(r"/jobs/(\w+)/search/(\d+)", url).group(1)
        page = int(re.search(r"/search/(\d+)", url).group(1))
        where = params["where"].lower()
        per = params["results_per_page"]
        total = totals.get(where, 120)
        if params.get("distance"):                     # broadening widens the pool
            total = int(total * (1 + params["distance"] / 25))
        results = []
        for i in range((page - 1) * per, min(page * per, total)):
            rnd = random.Random(f"{where}{i}")
            skills = ", ".join(rnd.sample(VOCAB, 4))
            base = 1_200_000 if country == "in" else 90_000
            sal = None if rnd.random() < 0.4 else base * rnd.uniform(0.7, 1.4)
            if i % 17 == 0 and sal and country != "in":
                sal = rnd.uniform(35, 60)             # hourly rate
            created = datetime.now(timezone.utc) - timedelta(days=rnd.randint(0, 29))
            results.append({"id": f"{where}-{i}", "title": params["what"].title(), "company": {"display_name": f"Company {i % 40}"},
                            "location": {"display_name": f"{params['where']}, area {i % 97}"}, "description": f"We need {skills}. Experience required.",
                            "created": created.isoformat(), "salary_min": sal, "salary_max": sal and sal * 1.1,
                            "salary_is_predicted": "1" if i % 7 == 0 else "0", "redirect_url": f"https://example.com/{i}"})
        return _Resp(200, {"count": total, "results": results})
    return fake_http_get


def install(totals: dict | None = None):
    """Patch the LLM + HTTP layers (call once at start)."""
    llm.structured, llm.plan_tool_calls = fake_structured, fake_plan_tool_calls
    tools._http_get = make_http(totals)
