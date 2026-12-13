"""Minimal Streamlit UI that handles the pause/resume.  Run: streamlit run app.py"""
import uuid

import streamlit as st
from langgraph.types import Command

from scout.graph import build_graph
from scout import llm, tools

# Save original live implementations before demo mode patches them
REAL_STRUCTURED = llm.structured
REAL_PLAN_TOOL_CALLS = llm.plan_tool_calls
REAL_HTTP_GET = tools._http_get

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎")
st.title("🔎 Talent Market Scout")

demo_mode = st.sidebar.checkbox("Demo mode (offline, synthetic data)", value=False)
confirm = st.sidebar.checkbox("Let me approve the search plan", value=False)

if demo_mode:
    from scout import demo
    demo.install()
else:
    llm.structured = REAL_STRUCTURED
    llm.plan_tool_calls = REAL_PLAN_TOOL_CALLS
    tools._http_get = REAL_HTTP_GET


@st.cache_resource
def get_graph():
    return build_graph()          # one MemorySaver shared across reruns -> paused threads survive


g = get_graph()
ss = st.session_state
ss.setdefault("cfg", None); ss.setdefault("pending", None); ss.setdefault("result", None)


def advance(inp):
    with st.spinner("Working..."):
        r = g.invoke(inp, ss.cfg)
    if r.get("__interrupt__"):
        ss.pending, ss.result = r["__interrupt__"][0].value, None
    else:
        ss.pending, ss.result = None, r


if ss.cfg is None or (ss.pending is None and ss.result is not None):
    with st.form("req"):
        role = st.text_input("Role", placeholder="Data Analyst")
        loc = st.text_input("Location", placeholder="Bangalore")
        extra = st.text_input("Optional details (seniority, remote/on-site, currency)")
        if st.form_submit_button("Build brief") and role and loc:
            ss.cfg = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": "ui"}}
            raw = f"{role}, {loc}" + (f" | {extra}" if extra else "")
            advance({"raw_request": raw, "confirm_plan": confirm})
            st.rerun()

if ss.pending:
    p = ss.pending
    if p["type"] == "clarify":
        st.info("I need a bit more detail before searching.")
        with st.form("clarify"):
            answers = [st.text_input(q, key=f"a{i}") for i, q in enumerate(p["questions"])]
            if st.form_submit_button("Continue"):
                advance(Command(resume=answers)); st.rerun()
    else:
        st.info("Review the search plan.")
        st.json(p["plan"])
        with st.form("plan"):
            titles = st.text_input("Override job titles (comma-separated) or leave blank to approve")
            if st.form_submit_button("Approve"):
                advance(Command(resume=titles)); st.rerun()

if ss.result:
    st.markdown(ss.result["markdown"])
    c1, c2 = st.columns(2)
    import json
    c1.download_button("Download JSON", json.dumps(ss.result["brief"], indent=2), "brief.json")
    c2.download_button("Download Markdown", ss.result["markdown"], "brief.md")
    if st.button("New request"):
        ss.cfg = ss.pending = ss.result = None; st.rerun()
