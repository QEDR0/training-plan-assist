"""Evaluate and collect answers for manual review."""

import argparse
import json
import tempfile
from pathlib import Path

from agent_project.llm import OpenRouterClient
from agent_project.research_mode.research import run_research
from agent_project.research_mode.retrieval import build_index


def create_output_directory(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="run-", dir=root))


def main():
    parser = argparse.ArgumentParser(description="Run the fixed lab 3 evaluation.")
    parser.add_argument(
        "--live", action="store_true", help="Also request paid model answers"
    )
    args = parser.parse_args()
    questions = json.loads(
        Path("data/research_questions.json").read_text(encoding="utf-8")
    )
    output = create_output_directory(Path("evidence/lab3"))
    index = build_index()
    model = OpenRouterClient() if args.live else None
    rows = []
    for case in questions:
        hits = index.search(case["question"])
        ids = [hit["id"] for hit in hits]
        row = {
            "id": case["id"],
            "question": case["question"],
            "answerable": case["answerable"],
            "expected_chunks": case["expected_chunks"],
            "retrieved": ids,
            "retrieval_hit": bool(set(ids) & set(case["expected_chunks"]))
            if case["answerable"]
            else None,
        }
        if model:
            trace = output / f"{case['id']}-trace.jsonl"
            result = run_research(model, index, case["question"], trace)
            row.update(
                {
                    "status": result.get("status"),
                    "answer": result.get("answer"),
                    "cost": result.get("cost"),
                }
            )
        rows.append(row)
        print(
            case["id"],
            "retrieval:",
            row["retrieval_hit"],
            "answer:",
            row.get("status", "not run"),
            flush=True,
        )
    answerable = [row for row in rows if row["answerable"]]
    report = {
        "retrieval_hit_at_3": sum(r["retrieval_hit"] for r in answerable)
        / len(answerable),
        "retrieval_note": "Hit@3 for answerable cases; no expected chunk otherwise.",
        "answer_note": "Review answers separately against the evidence.",
        "cases": rows,
    }
    target = output / (
        "live-evaluation.json" if args.live else "retrieval-evaluation.json"
    )
    target.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Report:", target)


if __name__ == "__main__":
    main()
