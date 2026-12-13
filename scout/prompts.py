from langchain_core.messages import HumanMessage, SystemMessage

from .config import COUNTRY_CURRENCY

COUNTRIES = ", ".join(sorted(COUNTRY_CURRENCY))


def intake_messages(raw: str, qa: list[dict], prefs: dict, force: bool):
    qa_txt = "\n".join(f"Q: {x['question']}\nA: {x['answer']}" for x in qa) or "(none)"
    sys = f"""You parse hiring requests for a job-market research agent.
Extract role, location, country (Adzuna code; one of: {COUNTRIES}), seniority, work_mode, currency.
Set is_clear=false and write 1-3 SHORT targeted questions ONLY if the request is genuinely ambiguous, e.g.
- the role is generic ("Engineer", "Manager", "Developer") with no discipline,
- the location is a state/country where a city choice matters, or the country cannot be inferred,
- an earlier answer was vague or contradictory.
If the role and location are specific enough to search, is_clear=true and list any assumptions you made.
Never invent details the user did not give. Use the clarification answers to fill gaps.
{"The user has already been asked enough questions: set is_clear=true and state your assumptions." if force else ""}"""
    human = f"""RAW REQUEST: {raw}
CLARIFICATIONS SO FAR:
{qa_txt}
KNOWN USER PREFERENCES: {prefs or '(none)'}"""
    return [SystemMessage(content=sys), HumanMessage(content=human)]


def plan_messages(req: dict):
    sys = ("You plan a job-postings search. Give 1-4 title variants (synonyms real employers use; "
           "do NOT drift to a different role), a freshness window in days (default 30), and a target count.")
    return [SystemMessage(content=sys), HumanMessage(content=f"REQUEST: {req}")]


def fetch_messages(plan: dict):
    sys = ("You gather job postings by calling the search_jobs tool. Make one call per title variant "
           "(max 4). Use exactly the given where, country, max_days_old and distance_km. "
           "Use results_per_page=50 and pages=ceil(target/50) (max 5) per call.")
    return [SystemMessage(content=sys), HumanMessage(content=f"SEARCH PLAN: {plan}")]


def skills_messages(batch: list[dict]):
    sys = """Extract the concrete skills each job posting requests: technologies, tools, methods, certifications,
languages. Use canonical names (write "PostgreSQL" not "Postgres"; "JavaScript" not "JS"). Skip vague soft-skill
phrases and benefits. Only use what the text says; if a snippet lists nothing, return an empty list.
Return one entry per posting using its exact id."""
    body = "\n\n".join(f"ID: {p['id']}\nTITLE: {p['title']}\nTEXT: {p['description']}" for p in batch)
    return [SystemMessage(content=sys), HumanMessage(content=body)]


def brief_messages(facts: str):
    sys = """You write a hiring-market brief for a customer success manager from COMPUTED FACTS.
Rules: use ONLY numbers that appear in the facts, written exactly as shown. Do not invent employers, salaries or
trends. 'summary' is 2-3 sentences. 'recommended_title' is the title job ads should use (prefer the most common
real title style). Choose exactly one outlook:
- Favourable: plenty of talent relative to demand; standard pay is competitive
- Competitive: many employers chasing the same profile; pay and ad quality matter
- Hard to fill: scarce talent or high demand; expect long time-to-hire or premium pay
Note: we only observe demand (postings), not talent supply; say so briefly in outlook_reason if evidence is thin."""
    return [SystemMessage(content=sys), HumanMessage(content=facts)]
