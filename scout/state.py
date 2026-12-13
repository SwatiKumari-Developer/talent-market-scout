"""Typed graph state. Every field is documented in the README."""
import operator
from typing import Annotated, TypedDict


class ScoutState(TypedDict, total=False):
    # --- input / intake ---
    raw_request: str                 # what the user typed (role, location, details)
    confirm_plan: bool               # optional 2nd pause: let user approve the search plan
    request: dict                    # ParsedRequest as dict (role, location, country, ...)
    is_clear: bool                   # routing flag #1 (clarify or skip)
    pending_questions: list[str]     # questions shown to the user at the pause
    qa: list[dict]                   # {question, answer} history
    clarification_rounds: int
    # --- plan / fetch ---
    plan: dict                       # SearchPlan + country/where/distance (broadened over retries)
    postings: list[dict]             # deduped postings across fetch rounds
    relevant_count: int              # routing flag #2 (enough postings or broaden)
    retries: int                     # broaden attempts used (max 2)
    # --- analysis (map-reduce with Send) ---
    analysis_set: list[dict]         # relevant postings sent to the LLM (capped)
    batch_results: Annotated[list[dict], operator.add]   # reducer: parallel batches append
    stats: dict                      # deterministic numbers computed from postings
    # --- output ---
    brief: dict
    markdown: str
    # --- audit trail (reducer so parallel nodes can append) ---
    notes: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
