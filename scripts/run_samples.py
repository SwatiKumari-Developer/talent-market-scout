"""Generate the two required sample runs into samples/ (needs real API keys in .env).

    python scripts/run_samples.py            # real LLM + Adzuna
    python scripts/run_samples.py --demo     # synthetic data, for a dry run only
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from scout import runner  # noqa: E402

RUNS = {
    "01_clear_data_analyst_bangalore": ("Data Analyst, Bangalore", None),
    "02_ambiguous_engineer_texas": ("Engineer, Texas",
                                    "Software engineering. Search the Austin area, Texas, USA; on-site or hybrid is fine."),
}

if __name__ == "__main__":
    if "--demo" in sys.argv:
        from scout import demo
        demo.install()
    root = pathlib.Path(__file__).resolve().parent.parent / "samples"
    for name, (req, scripted_answer) in RUNS.items():
        asked = []
        def answer(p, _a=scripted_answer, _asked=asked):
            _asked.append(p["questions"])
            return _a   # one free-text answer covering all questions
        state, _ = runner.run(req, answer)
        d = root / name; d.mkdir(parents=True, exist_ok=True)
        (d / "brief.json").write_text(json.dumps(state["brief"], indent=2, ensure_ascii=False))
        (d / "brief.md").write_text(state["markdown"])
        (d / "questions_asked.json").write_text(json.dumps(
            {"request": req, "questions_asked": asked, "answer_given": scripted_answer if asked else None}, indent=2))
        print("wrote", d)
