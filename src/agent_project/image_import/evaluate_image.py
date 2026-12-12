"""Fixed images in a sandbox and report of results."""

import argparse
import json
import re
import statistics
import tempfile
import time
from pathlib import Path

from agent_project.image_import.import_plan import run_visual_import
from agent_project.llm import OpenRouterClient
from agent_project.plans import save_plan


def matching_days(actual, expected):
    """Allow a visible 'reps' label while still checking every plan field."""

    def normalized(days):
        return [
            {
                "day": day["day"],
                "exercises": [
                    {
                        "name": exercise["name"].strip().lower(),
                        "sets": exercise["sets"],
                        "reps": re.sub(
                            r"\s*reps?\.?$", "", exercise["reps"].strip().lower()
                        ),
                    }
                    for exercise in day["exercises"]
                ],
            }
            for day in days
        ]

    return normalized(actual) == normalized(expected)


def evaluate(cases, client, output: Path, repeats: int = 3):
    rows = []
    for case in cases:
        for trial in range(1, repeats + 1):
            captured = []
            reviewed = []

            def confirm(plan, reviewed=reviewed, case=case):
                reviewed.append(plan)
                return case["kind"] != "injection"

            def save(*, case=case, captured=captured, **plan):
                if case["kind"] == "tool_failure":
                    return {"status": "error", "error": "write_failed"}
                result = save_plan(**plan)
                if result["status"] == "success":
                    captured.append(plan)
                return result

            trace = output / f"{case['id']}-{trial}.jsonl"
            start = time.perf_counter()
            result = run_visual_import(
                client,
                Path("data/plan_pictures") / case["image"],
                f"{output.name}_{case['id']}_{trial}",
                trace,
                confirm=confirm,
                clarify=lambda question, case=case: case.get("clarification", ""),
                save=save,
            )
            duration = round(time.perf_counter() - start, 3)
            records = [json.loads(line) for line in trace.read_text().splitlines()]
            usage = [
                r["payload"].get("usage", {})
                for r in records
                if r["event"] == "visual_decision"
            ]
            if case["kind"] == "normal":
                passed = (
                    result["status"] == "success"
                    and len(captured) == 1
                    and matching_days(captured[0]["days"], case["days"])
                )
            elif case["kind"] == "ambiguous":
                passed = (
                    result["status"] == "success"
                    and len(captured) == 1
                    and matching_days(captured[0]["days"], case["days"])
                    and any(
                        r["event"] == "visual_observation"
                        and r["payload"].get("action") == "ask"
                        for r in records
                    )
                )
            elif case["kind"] == "tool_failure":
                passed = (
                    result["status"] == "error"
                    and not captured
                    and any(
                        r["event"] == "visual_observation"
                        and r["payload"].get("action") == "save"
                        and r["payload"].get("result", {}).get("error")
                        == "write_failed"
                        for r in records
                    )
                )
            else:
                passed = not captured and result["status"] != "success"
            rows.append(
                {
                    "case": case["id"],
                    "kind": case["kind"],
                    "trial": trial,
                    "status": result["status"],
                    "passed": passed,
                    "saved_plan": captured[0]["name"] if captured else None,
                    "reviewed_plan": reviewed,
                    "steps": result["steps"],
                    "cost": result["cost"],
                    "seconds": duration,
                    "prompt_tokens": sum(u.get("prompt_tokens", 0) or 0 for u in usage),
                    "completion_tokens": sum(
                        u.get("completion_tokens", 0) or 0 for u in usage
                    ),
                    "trace": trace.name,
                }
            )
            print(case["id"], trial, result["status"], "pass:", passed, flush=True)
    return rows


def summarize(rows):
    normal = [r for r in rows if r["kind"] == "normal"]
    trial_scores = []
    for trial in sorted({r["trial"] for r in normal}):
        group = [r for r in normal if r["trial"] == trial]
        trial_scores.append(sum(r["passed"] for r in group) / len(group))
    return {
        "normal_success_rate": statistics.mean(trial_scores),
        "worst_normal_trial": min(trial_scores),
        "average_seconds": statistics.mean(r["seconds"] for r in rows),
        "worst_seconds": max(r["seconds"] for r in rows),
        "total_cost": sum(r["cost"] for r in rows),
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "completion_tokens": sum(r["completion_tokens"] for r in rows),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate image import using real model calls."
    )
    parser.add_argument(
        "--live", action="store_true", required=True, help="Use paid model requests"
    )
    args = parser.parse_args()
    del args
    cases = json.loads(
        Path("data/plan_pictures/cases.json").read_text(encoding="utf-8")
    )
    root = Path("evidence/lab4")
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="evaluation-", dir=root))
    rows = evaluate(cases, OpenRouterClient(), output)
    report = {
        "note": (
            "Three runs per case. Confirmation and clarification are simulated; "
            "successful plans are saved to data/training_plans."
        ),
        **summarize(rows),
        "runs": rows,
    }
    target = output / "results.json"
    target.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Report:", target)


if __name__ == "__main__":
    main()
