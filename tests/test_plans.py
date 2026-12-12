import json

import pytest

from agent_project.agent import execute_tool, run_agent
from agent_project.plans import delete_plan, list_plans, read_plan, save_plan

DAYS = [
    {
        "day": "Monday",
        "exercises": [{"name": "Bodyweight Squat", "sets": 3, "reps": "8-12"}],
    }
]


@pytest.fixture(autouse=True)
def plan_directory(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_project.plans.PLANS_DIR", tmp_path)


def test_create_read_and_prevent_overwrite():
    assert list_plans()["plans"] == []
    assert read_plan("week")["error"] == "not_found"
    assert save_plan("week", DAYS)["status"] == "success"
    assert save_plan("week", DAYS)["error"] == "already_exists"
    assert read_plan("week")["plan"]["days"] == DAYS
    assert list_plans()["plans"] == ["week"]


def test_validate_names_and_plan():
    assert save_plan("../escape", DAYS)["error"] == "invalid_arguments"
    assert read_plan("../escape")["error"] == "invalid_arguments"
    assert save_plan("week", DAYS + DAYS)["error"] == "invalid_arguments"
    assert (
        save_plan("week", [{"day": "Monday", "exercises": []}])["error"]
        == "invalid_arguments"
    )


def test_deletion_needs_real_confirmation():
    save_plan("week", DAYS)
    assert delete_plan("week")["error"] == "confirmation_required"
    assert (
        execute_tool("delete_plan", '{"name":"week","confirmed":true}')["error"]
        == "invalid_arguments"
    )
    assert (
        execute_tool("delete_plan", '{"name":"week"}')["error"]
        == "confirmation_required"
    )
    assert (
        execute_tool("delete_plan", '{"name":"week"}', lambda _: False)["error"]
        == "confirmation_required"
    )
    assert read_plan("week")["status"] == "success"
    assert (
        execute_tool("delete_plan", '{"name":"week"}', lambda _: True)["status"]
        == "success"
    )
    assert read_plan("week")["error"] == "not_found"


def model_reply(calls=None, text=None):
    return {
        "text": text,
        "tool_calls": calls or [],
        "usage": {"cost": 0.001},
        "model": "mock",
        "provider": "mock",
        "latency_ms": 1,
        "finish_reason": "tool_calls" if calls else "stop",
    }


def tool_call(name, args, call_id):
    return {"name": name, "arguments": json.dumps(args), "id": call_id}


def test_existing_plan_replan(tmp_path):
    save_plan("week", DAYS)

    class ReplanningClient:
        def __init__(self):
            self.turn = 0

        def complete(self, messages, tools=None):
            self.turn += 1
            if self.turn == 1:
                return model_reply(
                    [tool_call("save_plan", {"name": "week", "days": DAYS}, "1")]
                )
            if self.turn == 2:
                assert json.loads(messages[-1]["content"])["error"] == "already_exists"
                return model_reply([tool_call("read_plan", {"name": "week"}, "2")])
            assert json.loads(messages[-1]["content"])["status"] == "success"
            return model_reply(
                text="The plan already exists. Please choose another name."
            )

    trace = tmp_path / "run.jsonl"
    result = run_agent(ReplanningClient(), "Save this plan as week", trace)
    assert result["status"] == "success"
    assert "already exists" in result["text"]
    assert read_plan("week")["plan"]["days"] == DAYS


def test_deletion_requires_user(tmp_path):
    save_plan("week", DAYS)

    class DeletingClient:
        def __init__(self):
            self.turn = 0

        def complete(self, messages, tools=None):
            self.turn += 1
            if self.turn == 1:
                return model_reply([tool_call("delete_plan", {"name": "week"}, "1")])
            result = json.loads(messages[-1]["content"])
            assert result["error"] == "confirmation_required"
            return model_reply(text="Deletion was not confirmed.")

    result = run_agent(DeletingClient(), "Delete week", tmp_path / "delete.jsonl")
    assert result["status"] == "success"
    assert read_plan("week")["status"] == "success"
