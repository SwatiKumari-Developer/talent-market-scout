"""Run the graph to completion, handling interrupts via a callback."""
import uuid
from typing import Callable

from langgraph.types import Command

from .graph import build_graph


def run(raw_request: str, answer_fn: Callable[[dict], object], *, confirm_plan=False, user_id="default",
        graph=None, thread_id=None):
    """answer_fn(interrupt_payload) -> resume value. Returns (final_state, interrupts_seen)."""
    graph = graph or build_graph()
    cfg = {"configurable": {"thread_id": thread_id or str(uuid.uuid4()), "user_id": user_id}}
    inp = {"raw_request": raw_request, "confirm_plan": confirm_plan}
    seen = []
    while True:
        result = graph.invoke(inp, cfg)
        intr = result.get("__interrupt__")
        if not intr:
            return result, seen
        payload = intr[0].value
        seen.append(payload)
        inp = Command(resume=answer_fn(payload))
