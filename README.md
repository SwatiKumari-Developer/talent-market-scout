# Talent Market Scout Agent

A human-in-the-loop **LangGraph** agent that turns a hiring request ("Data Analyst, Bangalore") into an
evidence-backed talent market brief (JSON + Markdown): open jobs, pay, in-demand skills, hiring outlook.
Jobs come from the **Adzuna API**; the LLM is provider-agnostic (Claude / GPT / Gemini).

## Graph

```
START → intake ─(clear?)─ no ─→ clarify  ⏸ interrupt() ──resume──┐
          ▲                                                       │
          └───────────────────────────────────────────────────────┘ (re-parse with answers)
        yes ↓
      plan_search → [approve_plan ⏸ optional] → fetch ─(enough relevant postings?)─ no, retries<2 → broaden → fetch
                                                  │ yes, or retries used up
                                                  ↓
                     prepare_analysis ──Send ×N──→ analyse_batch (parallel, 50 postings each) → merge_stats → write_brief → END
```

| State field | Purpose |
|---|---|
| `raw_request`, `confirm_plan` | user input; flag for the optional 2nd pause |
| `request`, `is_clear`, `pending_questions` | parsed request and routing flag #1 |
| `qa`, `clarification_rounds` | question/answer history; capped at 2 rounds so vague answers can't loop |
| `plan` | titles, where, country, freshness, radius (widened by `broaden`) |
| `postings`, `relevant_count`, `retries` | deduped postings and routing flag #2 (max 2 broadenings) |
| `analysis_set`, `batch_results` (reducer `+`) | postings sent to the LLM; parallel batch outputs merged |
| `stats` | all numbers, computed in Python |
| `brief`, `markdown` | final outputs |
| `notes`, `errors` (reducer `+`) | audit trail that ends up in the brief's Run notes |

Checkpointer: `MemorySaver` (paused runs resume on the same `thread_id`). Store: `InMemoryStore` remembers a
user's preferred currency across runs (`user_id`).

## Key design decisions

- **LLM for language, code for numbers.** The LLM extracts skills (structured output) and writes the narrative/outlook.
  Counts, medians, quartiles, confidence tags and salary bands are computed deterministically in `scout/analysis.py`,
  so every figure traces to postings. A guard rejects any narrative containing numbers absent from the computed facts.
- **Tool calling:** `search_jobs` is a `@tool` bound to the model; the model chooses queries/pages per title variant.
  Location, country and freshness are enforced from the plan (the model can't drift off-target).
- **Confidence:** High ≥ 30 postings, Medium 10–29, Low < 10. Downgraded one level if evidence is mixed
  (salary IQR > 60% of median) or the run was degraded (broadened search / failed batches).
- **Salary:** only non-predicted Adzuna salaries count; hourly (< threshold) → ×2080; implausible/monthly values dropped; outliers trimmed (¼×–4× median).
- **Skills:** counted once per posting; aliases merged ("Postgres" → PostgreSQL) in code on top of the prompt.
- **Malformed output / failures:** `structured()` retries, then uses `FALLBACK_MODEL`; a failed analysis batch is isolated
  and noted; API 429/5xx/timeouts retry with backoff; zero postings still yields a valid, honest brief.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env      # add your LLM key + ADZUNA_APP_ID / ADZUNA_APP_KEY
```

## Run

```bash
python main.py "Data Analyst, Bangalore"                  # CLI; answers pauses in the terminal
python main.py "Engineer, Texas" --confirm-plan           # ambiguous + second pause (approve/edit plan)
python main.py "Software Engineer, Austin | senior, USD"  # optional details after " | "
streamlit run app.py                                      # web UI (handles the pause)
python scripts/run_samples.py                             # regenerate samples/
```

## Verify it works (no API keys needed)

```bash
pytest -q          # 18 tests: routing, pause/resume on same thread, retries, >200 postings via Send, failures
python main.py "Engineer, Texas" --demo     # full run with a rule-based LLM stand-in + synthetic jobs
```
The tests use `scout/demo.py` (fake LLM + fake Adzuna) to check the graph logic. They do **not** test real-model
quality; do a real run with your keys before submitting.

## Known limitations

- Adzuna returns only a ~500-char description snippet, so skill extraction under-counts skills.
- Adzuna's coverage is uneven (smaller markets/countries are thin); job boards over-represent some employers.
- Only demand is observed (postings), not talent supply, so the hiring outlook is an informed judgement, not a measurement.
- No FX conversion: if the requested currency differs from the country's, the brief says so and keeps local currency.
- `MemorySaver`/`InMemoryStore` are in-process; use SQLite/Postgres savers for persistence.
- Relevance filtering is title-token based and can miss unusual titles or admit near-matches.
