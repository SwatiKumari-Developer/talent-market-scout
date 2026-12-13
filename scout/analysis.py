"""Deterministic analysis. Anything numeric is computed here, never by the LLM,
so every number in the brief traces back to real postings."""
import math
import re
import statistics
from collections import Counter
from datetime import datetime, timezone

from .config import COUNTRY_CURRENCY

STOP = {"senior", "junior", "sr", "jr", "lead", "principal", "the", "and", "of", "a", "for", "in", "-", "ii", "iii"}

# ---------------- dedupe & relevance ----------------
def _key(p: dict) -> str:
    n = lambda s: re.sub(r"[^a-z0-9]", "", (s or "").lower())
    return f"{n(p.get('title'))}|{n(p.get('company'))}|{n(p.get('location'))}"


def dedupe(postings: list[dict]) -> list[dict]:
    seen_id, seen_key, out = set(), set(), []
    for p in postings:
        k = _key(p)
        if (p.get("id") and p["id"] in seen_id) or k in seen_key:
            continue
        seen_id.add(p.get("id")); seen_key.add(k); out.append(p)
    return out


def _tokens(s: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9+#.]+", (s or "").lower()) if t not in STOP and len(t) > 1]


def is_relevant(p: dict, patterns: list[str]) -> bool:
    """Title must contain >= 2/3 of the core tokens of the role or of any title variant."""
    title = set(_tokens(p.get("title", "")))
    for pat in patterns:
        core = _tokens(pat)
        if core and sum(t in title for t in core) >= math.ceil(len(core) * 2 / 3):
            return True
    return False


# ---------------- salary ----------------
HOURLY_MAX = {"USD": 300, "GBP": 200, "EUR": 200, "AUD": 300, "CAD": 300, "NZD": 300, "CHF": 300, "SGD": 200}
HOURS_PER_YEAR = 2080


def normalise_salary(p: dict, currency: str):
    """-> (annual_value | None, flag). Only real (non-predicted) disclosures count."""
    lo, hi = p.get("salary_min"), p.get("salary_max")
    if p.get("salary_predicted") or (lo is None and hi is None):
        return None, "none"
    vals = [float(v) for v in (lo, hi) if v]
    if not vals:
        return None, "none"
    mid = sum(vals) / len(vals)
    cap = HOURLY_MAX.get(currency)
    if cap and mid < cap:
        return mid * HOURS_PER_YEAR, "hourly_converted"
    if mid < 12000:                      # monthly / unknown period: don't guess
        return None, "ambiguous"
    return mid, "annual"


def salary_stats(postings: list[dict], currency: str) -> dict:
    vals, hourly, ambiguous = [], 0, 0
    for p in postings:
        v, flag = normalise_salary(p, currency)
        if flag == "hourly_converted": hourly += 1
        if flag == "ambiguous": ambiguous += 1
        if v: vals.append(v)
    dropped = 0
    if len(vals) >= 8:                   # outlier trim relative to the median
        m = statistics.median(vals)
        kept = [v for v in vals if m / 4 <= v <= m * 4]
        dropped, vals = len(vals) - len(kept), kept
    out = {"n_disclosed": len(vals), "share_disclosed": round(len(vals) / len(postings), 3) if postings else 0.0,
           "currency": currency, "period": "annual", "n_hourly_converted": hourly,
           "n_ambiguous_dropped": ambiguous, "n_outliers_dropped": dropped,
           "median": None, "p25": None, "p75": None}
    if vals:
        out["median"] = round(statistics.median(vals))
        if len(vals) >= 4:
            q = statistics.quantiles(vals, n=4, method="inclusive")
            out["p25"], out["p75"] = round(q[0]), round(q[2])
        else:
            out["p25"], out["p75"] = round(min(vals)), round(max(vals))
    return out


# ---------------- skills ----------------
_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgressql": "PostgreSQL", "psql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript", "py": "Python", "python3": "Python", "python": "Python",
    "powerbi": "Power BI", "microsoftpowerbi": "Power BI", "msexcel": "Excel", "microsoftexcel": "Excel", "excel": "Excel",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "aws": "AWS", "amazonwebservices": "AWS",
    "gcp": "GCP", "googlecloud": "GCP", "googlecloudplatform": "GCP", "azure": "Azure", "microsoftazure": "Azure",
    "reactjs": "React", "react": "React", "nodejs": "Node.js", "node": "Node.js", "golang": "Go",
    "ml": "Machine Learning", "machinelearning": "Machine Learning", "sklearn": "scikit-learn",
    "scikitlearn": "scikit-learn", "sql": "SQL", "mysql": "MySQL", "tableau": "Tableau", "docker": "Docker",
    "ci/cd": "CI/CD", "cicd": "CI/CD", "nosql": "NoSQL", "mongodb": "MongoDB", "mongo": "MongoDB",
}


def canonical_skill(s: str) -> str:
    s = (s or "").strip()
    key = re.sub(r"[^a-z0-9+#./]", "", s.lower())
    if key in _ALIASES:
        return _ALIASES[key]
    return s if any(c.isupper() for c in s) else s.title()


def count_skills(batch_results: list[dict]):
    """Count each skill once per posting. -> (Counter, n_postings_with_skill_data)"""
    counter, n = Counter(), 0
    for br in batch_results:
        if not br.get("ok"):
            continue
        for _pid, skills in br["items"].items():
            n += 1
            counter.update({canonical_skill(s) for s in skills if s and s.strip()})
    return counter, n


# ---------------- demand ----------------
def _age_days(created: str):
    try:
        d = datetime.fromisoformat(created.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return max(0, (datetime.now(timezone.utc) - d).days)
    except Exception:
        return None


def compute_stats(relevant: list[dict], n_fetched: int, batch_results: list[dict], country: str) -> dict:
    currency = COUNTRY_CURRENCY.get(country, "USD")
    ages = [a for a in (_age_days(p.get("created", "")) for p in relevant) if a is not None]
    employers = Counter(p["company"] for p in relevant if p.get("company"))
    skills, n_skill = count_skills(batch_results)
    return {
        "n_fetched": n_fetched,
        "n_relevant": len(relevant),
        "demand": {
            "median_age_days": statistics.median(ages) if ages else None,
            "share_last_7_days": round(sum(a <= 7 for a in ages) / len(ages), 3) if ages else None,
            "n_with_date": len(ages),
            "top_employers": employers.most_common(5),
        },
        "salary": salary_stats(relevant, currency),
        "skills": {"n_postings_analysed": n_skill, "failed_batches": sum(not b.get("ok") for b in batch_results),
                   "top": [{"skill": k, "count": v, "share": round(v / n_skill, 3)}
                           for k, v in skills.most_common(15)] if n_skill else []},
    }


# ---------------- confidence ----------------
def confidence_for(n: int, spread: float | None = None, degraded: bool = False) -> str:
    """High >= 30 postings, Medium 10-29, Low < 10. Downgrade one level when evidence is
    mixed (salary IQR wider than 60% of the median) or the run was degraded (broadened
    search / failed batches)."""
    level = 2 if n >= 30 else 1 if n >= 10 else 0
    if spread is not None and spread > 0.6:
        level -= 1
    if degraded:
        level -= 1
    return ["Low", "Medium", "High"][max(level, 0)]


def build_insights(stats: dict, degraded: bool) -> list[dict]:
    out, d, s, k = [], stats["demand"], stats["salary"], stats["skills"]
    n = stats["n_relevant"]
    if n:
        bits = [f"{n} relevant open postings found"]
        if d["median_age_days"] is not None:
            bits.append(f"median posting age {d['median_age_days']:g} days")
            bits.append(f"{round(d['share_last_7_days'] * 100)}% posted in the last 7 days")
        out.append({"statement": "; ".join(bits) + ".", "confidence": confidence_for(d["n_with_date"] or n, None, degraded),
                    "postings_count": n})
    if d["top_employers"]:
        top = ", ".join(f"{c} ({v})" for c, v in d["top_employers"][:3])
        out.append({"statement": f"Top hiring employers: {top}.",
                    "confidence": confidence_for(sum(v for _, v in d["top_employers"]), None, degraded),
                    "postings_count": sum(v for _, v in d["top_employers"])})
    if n:
        out.append({"statement": f"{round(s['share_disclosed'] * 100)}% of postings ({s['n_disclosed']} of {n}) disclose real pay.",
                    "confidence": confidence_for(n, None, degraded), "postings_count": n})
    if s["n_disclosed"]:
        spread = (s["p75"] - s["p25"]) / s["median"] if s["median"] else None
        out.append({"statement": f"Median annual pay {s['currency']} {s['median']:,}; middle 50% between {s['p25']:,} and {s['p75']:,}.",
                    "confidence": confidence_for(s["n_disclosed"], spread, degraded), "postings_count": s["n_disclosed"]})
    if k["top"]:
        top = ", ".join(f"{x['skill']} ({x['count']})" for x in k["top"][:5])
        out.append({"statement": f"Most requested skills (each counted once per posting): {top}.",
                    "confidence": confidence_for(k["n_postings_analysed"], None, degraded or k["failed_batches"] > 0),
                    "postings_count": k["n_postings_analysed"]})
    return out


def fallback_outlook(stats: dict) -> tuple[str, str]:
    """Heuristic used only if the LLM fails. Demand-side signals only (no supply data)."""
    n = stats["n_relevant"]
    if n >= 100:
        return "Competitive", f"{n} open postings indicates many employers hiring for this profile (heuristic fallback)."
    if n >= 30:
        return "Competitive", f"{n} open postings; moderate demand (heuristic fallback)."
    return "Favourable", f"Only {n} open postings found; little competing demand (heuristic fallback, low evidence)."
