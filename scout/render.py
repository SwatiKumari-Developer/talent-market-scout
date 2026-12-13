from .schemas import MarketBrief


def to_markdown(b: MarketBrief) -> str:
    r, n = b.recommendations, b.run_notes
    L = [f"# Talent Market Brief: {b.role} — {b.location}", "", "## Summary", b.summary, "", "## Insights",
         "| Insight | Confidence | Postings |", "|---|---|---|"]
    L += [f"| {i.statement} | {i.confidence} | {i.postings_count} |" for i in b.insights]
    L += ["", "## Recommendations", f"- **Suggested job title:** {r.job_title}"]
    if r.salary_band:
        s = r.salary_band
        L.append(f"- **Salary band ({s.period}, {s.currency}):** {s.low:,.0f} – {s.high:,.0f} (median {s.median:,.0f}, "
                 f"from {s.based_on_postings} postings that disclose pay)")
    if r.salary_note:
        L.append(f"- **Salary note:** {r.salary_note}")
    L.append(f"- **Lead the job description with:** {', '.join(r.top_skills) or 'n/a'}")
    L += ["", f"## Hiring outlook: {b.hiring_outlook.rating}", b.hiring_outlook.reason, "", "## Run notes"]
    if n.questions_and_answers:
        L.append("**Questions asked and answers given**")
        L += [f"- Q: {x.question}  \n  A: {x.answer}" for x in n.questions_and_answers]
    else:
        L.append("- No clarifying questions were needed.")
    L += [f"- Postings fetched: {n.postings_fetched}; relevant: {n.postings_relevant}; "
          f"analysed for skills: {n.postings_analysed_for_skills}",
          f"- Search retries (broadening) used: {n.search_retries_used}"]
    L += [f"- Assumption/note: {a}" for a in n.assumptions]
    L += [f"- Error: {e}" for e in n.errors]
    return "\n".join(L)
