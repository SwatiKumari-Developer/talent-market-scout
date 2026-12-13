"""CLI: python main.py "Data Analyst, Bangalore"   (add --demo to run offline with synthetic data)"""
import argparse
import json
import logging
import pathlib

from scout import runner


def cli_answer(payload: dict):
    if payload["type"] == "clarify":
        print("\nI need a bit more detail:")
        for i, q in enumerate(payload["questions"], 1):
            print(f"  {i}. {q}")
        return [input(f"  Answer {i}: ") for i in range(1, len(payload["questions"]) + 1)]
    print("\nProposed search plan:", json.dumps(payload["plan"], indent=2))
    return input("Press Enter to approve, or type comma-separated job titles to use instead: ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("request", help='e.g. "Data Analyst, Bangalore" (optionally " | senior, remote, INR")')
    ap.add_argument("--confirm-plan", action="store_true", help="pause to approve/edit the search plan")
    ap.add_argument("--demo", action="store_true", help="offline: fake LLM + synthetic postings (no keys needed)")
    ap.add_argument("--out", default="out", help="folder for brief.json / brief.md")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if a.demo:
        from scout import demo
        demo.install()
    state, qs = runner.run(a.request, cli_answer, confirm_plan=a.confirm_plan)
    out = pathlib.Path(a.out); out.mkdir(exist_ok=True)
    (out / "brief.json").write_text(json.dumps(state["brief"], indent=2, ensure_ascii=False))
    (out / "brief.md").write_text(state["markdown"])
    print("\n" + state["markdown"] + f"\n\nSaved to {out}/brief.json and {out}/brief.md")


if __name__ == "__main__":
    main()
