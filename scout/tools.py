"""The jobs API exposed as a LangChain tool (Adzuna)."""
import json
import os
import time

import requests
from langchain_core.tools import tool

from .config import COUNTRY_CURRENCY

BASE = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
TIMEOUT = 15


def _http_get(url: str, params: dict) -> requests.Response:
    """Separated so tests can patch it."""
    return requests.get(url, params=params, timeout=TIMEOUT)


def _get_with_retry(url: str, params: dict, tries: int = 3):
    """Retry on timeouts, 429 and 5xx with exponential backoff. Returns (json|None, error|None)."""
    err = None
    for i in range(tries):
        try:
            r = _http_get(url, params)
            if r.status_code == 200:
                return r.json(), None
            if r.status_code in (429, 500, 502, 503, 504):
                err = f"HTTP {r.status_code}"
                wait = float(r.headers.get("Retry-After", 2 ** i)) if r.status_code == 429 else 2 ** i
                time.sleep(min(wait, 8))
                continue
            return None, f"HTTP {r.status_code} (not retryable): {r.text[:120]}"
        except (requests.Timeout, requests.ConnectionError) as e:
            err = f"{type(e).__name__}"
            time.sleep(2 ** i)
        except ValueError:
            return None, "Invalid JSON from jobs API"
    return None, f"gave up after {tries} tries ({err})"


def _normalise(r: dict) -> dict:
    return {
        "id": str(r.get("id", "")),
        "title": (r.get("title") or "").strip(),
        "company": ((r.get("company") or {}).get("display_name") or "").strip(),
        "location": ((r.get("location") or {}).get("display_name") or "").strip(),
        "description": (r.get("description") or "")[:700],   # Adzuna only returns a snippet
        "created": r.get("created", ""),
        "salary_min": r.get("salary_min"),
        "salary_max": r.get("salary_max"),
        # Adzuna fills salary with its own estimates when the ad has none -> not real disclosure
        "salary_predicted": str(r.get("salary_is_predicted", "0")) == "1",
        "url": r.get("redirect_url", ""),
    }


@tool
def search_jobs(what: str, where: str, country: str = "us", max_days_old: int = 30,
                distance_km: int = 0, pages: int = 2, results_per_page: int = 50) -> str:
    """Search real job postings on the Adzuna API.

    Args:
        what: job title / keywords, e.g. "data analyst".
        where: city or region, e.g. "Bangalore" or "Texas".
        country: Adzuna 2-letter country code (us, gb, in, au, ca, de, ...).
        max_days_old: only postings created within this many days.
        distance_km: search radius around `where` in km (0 = API default).
        pages: how many result pages to pull (1-5).
        results_per_page: 10-50.

    Returns a JSON string: {"ok": bool, "error": str|null, "total_available": int, "postings": [...]}.
    """
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return json.dumps({"ok": False, "error": "ADZUNA_APP_ID / ADZUNA_APP_KEY not set", "postings": []})
    country = (country or "us").lower()
    if country not in COUNTRY_CURRENCY:
        return json.dumps({"ok": False, "error": f"unsupported country '{country}'", "postings": []})

    postings, total, error = [], 0, None
    for page in range(1, max(1, min(pages, 5)) + 1):
        params = {"app_id": app_id, "app_key": app_key, "what": what, "where": where,
                  "max_days_old": max_days_old, "results_per_page": max(10, min(results_per_page, 50)),
                  "content-type": "application/json"}
        if distance_km:
            params["distance"] = distance_km
        data, err = _get_with_retry(BASE.format(country=country, page=page), params)
        if err:
            error = err
            break
        total = data.get("count", total)
        batch = data.get("results", [])
        postings += [_normalise(r) for r in batch]
        if len(batch) < params["results_per_page"]:
            break
    # partial results are still returned; error is reported alongside
    return json.dumps({"ok": error is None, "error": error, "total_available": total, "postings": postings})
