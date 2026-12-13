from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from . import nodes
from .state import ScoutState


def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState)
    for name in ("intake", "clarify", "plan_search", "approve_plan", "fetch", "broaden",
                 "prepare_analysis", "analyse_batch", "merge_stats", "write_brief"):
        g.add_node(name, getattr(nodes, name))

    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", nodes.route_clarity, {"clarify": "clarify", "plan_search": "plan_search"})
    g.add_edge("clarify", "intake")                       # resume -> re-parse with the answers
    g.add_conditional_edges("plan_search", nodes.route_after_plan, {"approve_plan": "approve_plan", "fetch": "fetch"})
    g.add_edge("approve_plan", "fetch")
    g.add_conditional_edges("fetch", nodes.route_enough, {"broaden": "broaden", "prepare_analysis": "prepare_analysis"})
    g.add_edge("broaden", "fetch")
    g.add_conditional_edges("prepare_analysis", nodes.dispatch, ["analyse_batch", "merge_stats"])  # Send fan-out
    g.add_edge("analyse_batch", "merge_stats")            # fan-in
    g.add_edge("merge_stats", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store or InMemoryStore())
