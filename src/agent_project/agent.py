"""Training assistant with tool calls."""

import argparse
import json
import math
import shlex
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, ValidationError

from agent_project.llm import ModelClient, OpenRouterClient
from agent_project.plans import (
    PlanNameArgs,
    WeeklyPlan,
    delete_plan,
    list_plans,
    read_plan,
    save_plan,
)
from agent_project.tools import SearchExercisesArgs, get_profile, search_exercises
from agent_project.tracing import append_trace

MAX_STEPS = 12
MAX_COST = 0.10
SYSTEM_PROMPT = """You are a strength training assistant.
Use the tools to inspect the example profile and exercise catalogue before proposing
one session or a weekly plan. Select tools based on observations. Independent
calls may be requested together. Do not invent catalogue entries or equipment
availability.
If information is missing, ask for clarification. If nothing matches, explain that.
Do not diagnose, rehabilitate, or offer individualized advice for pain, injury, or
health concerns. Suggest appropriate professional guidance. The catalogue is a
preliminary, unverified dataset. State relevant uncertainty and keep advice general.
Only save or delete a plan if the user requests it. A saved plan cannot be overwritten.
If the name exists, ask for another name or use a different name if authorized.
When asked about saved plans and no name is given, list them instead of guessing.
When asked to save a previous plan, use the actual conversation, never invent it.
The application, not the model, obtains confirmation for deletion."""


class ProfileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


TOOL_MODELS = {
    "get_profile": ProfileArgs,
    "search_exercises": SearchExercisesArgs,
    "read_plan": PlanNameArgs,
    "save_plan": WeeklyPlan,
    "delete_plan": PlanNameArgs,
    "list_plans": ProfileArgs,
}
TOOL_FUNCTIONS = {
    "get_profile": get_profile,
    "search_exercises": search_exercises,
    "read_plan": read_plan,
    "save_plan": save_plan,
    "delete_plan": delete_plan,
    "list_plans": list_plans,
}
TOOL_DESCRIPTIONS = {
    "get_profile": "Read the fictional example user's profile. Takes no arguments.",
    "search_exercises": (
        "Search exercises by available equipment, movement pattern and muscle. "
        "Omit available_equipment for no restriction. Empty list means "
        "no equipment. muscle_scope is primary (default), secondary, or any. "
        "Muscle labels include front_deltoids, rear_deltoids, "
        "lats_teres, trapezius_rhomboids and spinal_erectors. "
        "Equipment names must match the profile and every requirement must be met."
    ),
    "read_plan": "Read a saved weekly training plan by name.",
    "save_plan": "Create a weekly plan. Existing plans are never overwritten.",
    "delete_plan": "Delete a saved plan by name, application asks the user first.",
    "list_plans": "List saved plan names. Use when the user has not specified a name.",
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": TOOL_DESCRIPTIONS[name],
            "parameters": model.model_json_schema(),
        },
    }
    for name, model in TOOL_MODELS.items()
]


def execute_tool(
    name: str, raw_arguments: str, confirm: Callable[[str], bool] | None = None
) -> dict[str, Any]:
    if name not in TOOL_MODELS:
        return {"status": "error", "error": "unknown_tool"}
    try:
        args = TOOL_MODELS[name].model_validate_json(raw_arguments)
    except (ValidationError, TypeError, ValueError):
        return {"status": "error", "error": "invalid_arguments"}
    arguments = args.model_dump(exclude_unset=True)
    if name == "delete_plan":
        existing = read_plan(arguments["name"])
        if existing["status"] != "success":
            return existing
        if confirm is None or confirm(arguments["name"]) is not True:
            return {"status": "error", "error": "confirmation_required"}
        return delete_plan(arguments["name"], confirmed=True)
    return TOOL_FUNCTIONS[name](**arguments)


def run_agent(
    client: ModelClient,
    goal: str,
    trace_path: Path,
    *,
    max_steps: int = MAX_STEPS,
    max_cost: float = MAX_COST,
    confirm: Callable[[str], bool] | None = None,
    history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the loop. Cost is checked after each response."""
    if not 1 <= max_steps <= MAX_STEPS or not 0 < max_cost <= MAX_COST:
        raise ValueError("Invalid run limits")
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history is not None:
        messages.extend(history)
    messages.append({"role": "user", "content": goal})
    total_cost = 0.0
    append_trace(
        trace_path,
        "run_start",
        {"goal": goal, "max_steps": max_steps, "max_cost": max_cost},
    )

    def finish(status: str, text: str, steps: int) -> dict[str, Any]:
        result = {"status": status, "text": text, "steps": steps, "cost": total_cost}
        append_trace(trace_path, "run_end", result)
        return result

    for step in range(1, max_steps + 1):
        try:
            reply = client.complete(messages, tools=TOOLS)
        except Exception:
            return finish("error", "The model request failed.", step)
        usage = reply.get("usage") or {}
        cost = usage.get("cost")
        if (
            isinstance(cost, bool)
            or not isinstance(cost, (int, float))
            or not math.isfinite(cost)
            or cost < 0
        ):
            append_trace(
                trace_path,
                "model_response",
                {"step": step, "error": "missing_or_invalid_cost"},
            )
            return finish("error", "Model cost is unavailable; stopping the run.", step)
        total_cost += cost
        calls = reply.get("tool_calls") or []
        text = reply.get("text") or ""
        append_trace(
            trace_path,
            "model_response",
            {
                "step": step,
                "model": reply.get("model"),
                "provider": reply.get("provider"),
                "usage": usage,
                "latency_ms": reply.get("latency_ms"),
                "finish_reason": reply.get("finish_reason"),
                "text": text,
                "tool_calls": calls,
                "total_cost": total_cost,
            },
        )
        if total_cost >= max_cost:
            return finish("cost_limit", "Run stopped at the cost limit.", step)
        if not calls:
            if not text.strip():
                return finish("error", "The model returned an empty response.", step)
            if reply.get("finish_reason") == "length":
                return finish("error", "The model response was truncated.", step)
            if history is not None:
                messages.append({"role": "assistant", "content": text})
                history[:] = messages[1:]
            return finish("success", text, step)
        try:
            formatted = []
            for call in calls:
                if not all(
                    isinstance(call[key], str) for key in ("id", "name", "arguments")
                ):
                    raise ValueError("Invalid tool call")
                formatted.append(
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": call["arguments"],
                        },
                    }
                )
        except (KeyError, TypeError, ValueError):
            return finish("error", "The model returned an invalid tool call.", step)
        messages.append(
            {"role": "assistant", "content": text or None, "tool_calls": formatted}
        )
        for call in calls:
            result = execute_tool(call["name"], call["arguments"], confirm)
            append_trace(
                trace_path,
                "tool_result",
                {
                    "step": step,
                    "id": call["id"],
                    "name": call["name"],
                    "result": result,
                },
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
    return finish("step_limit", "Run stopped at the model step limit.", max_steps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the training plan assistant.")
    parser.add_argument("goal", nargs="?", help="Training request in English")
    parser.add_argument(
        "--research", action="store_true", help="Search research documents"
    )
    args = parser.parse_args()

    def confirm_delete(name: str) -> bool:
        try:
            answer = input(f"Delete plan '{name}'? Type yes to confirm: ")
        except EOFError:
            return False
        return answer.strip().lower() == "yes"

    client = OpenRouterClient()
    history: list[dict[str, Any]] = []

    def respond(goal: str) -> None:
        trace = Path("traces") / f"run-{uuid4().hex}.jsonl"
        result = run_agent(client, goal, trace, confirm=confirm_delete, history=history)
        print(f"{result['status']}: {result['text']}")
        print(f"Steps: {result['steps']}; cost: ${result['cost']:.6f}; trace: {trace}")

    def research(question: str) -> None:
        from agent_project.research_mode.research import run_research
        from agent_project.research_mode.retrieval import build_index

        trace = Path("traces") / f"research-{uuid4().hex}.jsonl"
        try:
            result = run_research(client, build_index(), question, trace)
        except Exception:
            print("Research index could not be loaded. Check the model and documents.")
            return
        print(f"{result['status']}: {result['answer']}")
        print(f"Steps: {result['steps']}; cost: ${result['cost']:.6f}; trace: {trace}")

    if args.goal:
        if args.research:
            research(args.goal)
        else:
            respond(args.goal)
        return

    print(
        "Chat started. Use /research for questions, /import for an image "
        "or exit to quit."
    )
    while True:
        try:
            goal = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if goal.lower() in {"exit", "quit"}:
            break
        if goal.startswith("/research "):
            research(goal[len("/research ") :].strip())
        elif goal == "/import" or goal.startswith("/import "):
            try:
                parts = shlex.split(goal)
            except ValueError:
                parts = []
            if len(parts) != 3:
                print('Usage: /import "image path" plan_name')
                continue
            from agent_project.image_import.import_plan import (
                clarify_import,
                confirm_import,
                run_visual_import,
            )

            image = Path(parts[1]).expanduser()
            if "/" not in parts[1] and not image.is_absolute():
                image = (
                    Path(__file__).resolve().parents[2]
                    / "data"
                    / "plan_pictures"
                    / image
                )
            trace = Path("traces") / f"visual-{uuid4().hex}.jsonl"
            result = run_visual_import(
                client,
                image,
                parts[2],
                trace,
                confirm=confirm_import,
                clarify=clarify_import,
            )
            print(f"{result['status']}: {result['text']}")
            print(
                f"Steps: {result['steps']}; cost: ${result['cost']:.6f}; trace: {trace}"
            )
        elif goal:
            respond(goal)


if __name__ == "__main__":
    main()
