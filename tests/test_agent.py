import json

from agent_project.agent import execute_tool, run_agent
from agent_project.llm import MockClient


def response(text=None, calls=None, cost=0.001):
    return {
        "text": text,
        "tool_calls": calls or [],
        "usage": {"cost": cost, "prompt_tokens": 10, "completion_tokens": 2},
        "model": "mock",
        "provider": "mock",
        "latency_ms": 1,
        "finish_reason": "stop",
    }


def call(name, arguments, identifier="call_1"):
    return {"id": identifier, "name": name, "arguments": json.dumps(arguments)}


def test_agent_run_trace(tmp_path):
    trace = tmp_path / "run.jsonl"
    client = MockClient(
        [
            response(calls=[call("get_profile", {})]),
            response(
                calls=[
                    call(
                        "search_exercises",
                        {"available_equipment": [], "movement_pattern": "squat"},
                    )
                ]
            ),
            response(text="A bodyweight squat is available."),
        ]
    )
    result = run_agent(client, "Suggest a session", trace)
    records = [json.loads(line) for line in trace.read_text().splitlines()]
    assert result["status"] == "success"
    assert result["steps"] == 3
    assert [r["event"] for r in records].count("tool_result") == 2
    assert records[-2]["payload"]["model"] == "mock"


def test_agent_handles_empty_search(tmp_path):
    class ObservingClient:
        def __init__(self):
            self.turn = 0

        def complete(self, messages, tools=None):
            self.turn += 1
            if self.turn == 1:
                return response(calls=[call("search_exercises", {"muscle": "unknown"})])
            observation = json.loads(messages[-1]["content"])
            assert observation["count"] == 0
            return response(text="No matching exercises were found.")

    result = run_agent(ObservingClient(), "Find an exercise", tmp_path / "run.jsonl")
    assert result["status"] == "success"
    assert "No matching" in result["text"]


def test_tool_validation():
    assert execute_tool("delete_everything", "{}")["error"] == "unknown_tool"
    assert execute_tool("get_profile", '{"extra": 1}')["error"] == "invalid_arguments"
    assert execute_tool("search_exercises", "[]")["error"] == "invalid_arguments"
    assert execute_tool("search_exercises", "{")["error"] == "invalid_arguments"


def test_limits_and_missing_cost(tmp_path):
    repeated = response(calls=[call("get_profile", {})])
    result = run_agent(MockClient([repeated]), "goal", tmp_path / "steps", max_steps=1)
    assert result["status"] == "step_limit"

    result = run_agent(
        MockClient([response(text="done", cost=0.1)]), "goal", tmp_path / "cost"
    )
    assert result["status"] == "cost_limit"

    result = run_agent(
        MockClient([response(text="done", cost=None)]), "goal", tmp_path / "missing"
    )
    assert result["status"] == "error"


def test_conversation_history(tmp_path):
    class ConversationClient:
        def __init__(self):
            self.turn = 0

        def complete(self, messages, tools=None):
            self.turn += 1
            if self.turn == 1:
                return response(text="I can make a weekly plan.")
            assert messages[-3]["content"] == "I want a weekly plan"
            assert messages[-2]["content"] == "I can make a weekly plan."
            assert messages[-1]["content"] == "Use my example profile"
            return response(text="I will use your example profile for the weekly plan.")

    history = []
    client = ConversationClient()
    run_agent(client, "I want a weekly plan", tmp_path / "first", history=history)
    result = run_agent(
        client, "Use my example profile", tmp_path / "second", history=history
    )
    assert result["status"] == "success"
    assert len(history) == 4


def test_list_plans_tool(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_project.plans.PLANS_DIR", tmp_path)
    (tmp_path / "week.json").write_text("{}")
    assert execute_tool("list_plans", "{}") == {"status": "success", "plans": ["week"]}
    assert execute_tool("list_plans", '{"name":"week"}')["error"] == "invalid_arguments"
