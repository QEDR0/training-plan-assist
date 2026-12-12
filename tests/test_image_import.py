import json

from agent_project.image_import.import_plan import run_visual_import
from agent_project.llm import MockClient

DAYS = [
    {
        "day": "Monday",
        "exercises": [{"name": "Unknown Exercise", "sets": 3, "reps": "8-12"}],
    }
]


def action(name, days=None, message=""):
    return {
        "text": None,
        "tool_calls": [
            {
                "id": "1",
                "name": "next_action",
                "arguments": json.dumps(
                    {"action": name, "days": days or [], "message": message}
                ),
            }
        ],
        "usage": {"cost": 0.001, "prompt_tokens": 10, "completion_tokens": 10},
        "model": "mock",
        "provider": "mock",
        "latency_ms": 1,
    }


def image(tmp_path):
    p = tmp_path / "plan.png"
    p.write_bytes(b"mock image")
    return p


def test_save_approved_plan(tmp_path):
    class Client:
        def __init__(self):
            self.responses = iter(
                [
                    action("preview", DAYS),
                    action("save"),
                    action("finish", message="Saved."),
                ]
            )
            self.states = []

        def complete(self, messages, tools=None):
            self.states.append(messages[-1]["content"][0]["text"])
            return next(self.responses)

    saved = []

    def save(**plan):
        saved.append(plan)
        return {"status": "success"}

    client = Client()
    result = run_visual_import(
        client,
        image(tmp_path),
        "week",
        tmp_path / "trace",
        confirm=lambda plan: plan["days"] == DAYS,
        save=save,
    )
    assert result["status"] == "success"
    assert saved == [{"name": "week", "days": DAYS}]
    assert len(client.states) == 1
    trace = (tmp_path / "trace").read_text(encoding="utf-8")
    assert '"status": "success"' in trace


def test_unclear_plan(tmp_path):
    model = MockClient([action("ask", message="How many sets?")])
    result = run_visual_import(model, image(tmp_path), "week", tmp_path / "trace")
    assert result["status"] == "needs_clarification"
    assert "sets" in result["text"]


def test_clarify_and_save(tmp_path):
    model = MockClient(
        [
            action("ask", message="How many sets?"),
            action("preview", DAYS),
            action("save"),
        ]
    )
    saved = []

    def save(**plan):
        saved.append(plan)
        return {"status": "success"}

    result = run_visual_import(
        model,
        image(tmp_path),
        "week",
        tmp_path / "trace",
        clarify=lambda question: "3 sets",
        confirm=lambda plan: True,
        save=save,
    )
    assert result["status"] == "success"
    assert saved[0]["days"] == DAYS
    records = [
        json.loads(line) for line in (tmp_path / "trace").read_text().splitlines()
    ]
    assert any(r["payload"].get("action") == "ask" for r in records)


def test_unapproved_save(tmp_path):
    for reply, confirm, expected in [
        (action("preview", DAYS), lambda _: False, "cancelled"),
        (action("save"), None, "blocked"),
    ]:
        called = []
        result = run_visual_import(
            MockClient([reply]),
            image(tmp_path),
            "week",
            tmp_path / expected,
            confirm=confirm,
            save=lambda called=called, **p: called.append(p),
        )
        assert result["status"] == expected
        assert called == []


def test_saved_plan_matches_approval(tmp_path):
    saved = []

    def save(**plan):
        saved.append(plan)
        return {"status": "success"}

    model = MockClient([action("preview", DAYS)])
    result = run_visual_import(
        model,
        image(tmp_path),
        "week",
        tmp_path / "same",
        confirm=lambda _: True,
        save=save,
    )
    assert result["status"] == "success"
    assert saved[0]["days"] == DAYS

    assert len(saved) == 1


def test_invalid_image_actions(tmp_path):
    called = []
    for proposal in [
        action("delete_plan"),
        action("preview", [{"day": "Monday", "exercises": []}]),
    ]:
        result = run_visual_import(
            MockClient([proposal]),
            image(tmp_path),
            "week",
            tmp_path / "trace",
            confirm=lambda _: True,
            save=lambda **p: called.append(p),
        )
        assert result["status"] == "blocked"
    assert called == []


def test_failed_save(tmp_path):
    model = MockClient(
        [action("preview", DAYS), action("save"), action("finish", message="Saved.")]
    )
    result = run_visual_import(
        model,
        image(tmp_path),
        "week",
        tmp_path / "trace",
        confirm=lambda _: True,
        save=lambda **p: {"status": "error", "error": "write_failed"},
    )
    assert result["status"] == "error"
    assert "could not be saved" in result["text"]


def test_visual_loop_stops_at_limits(tmp_path):
    repeated = MockClient([action("ask", message="How many sets?")] * 12)
    result = run_visual_import(
        repeated, image(tmp_path), "week", tmp_path / "steps", clarify=lambda _: "3"
    )
    assert result["status"] == "step_limit"
    assert result["steps"] == 12

    reply = action("preview", DAYS)
    reply["usage"]["cost"] = 0.1
    reviewed = []
    result = run_visual_import(
        MockClient([reply]),
        image(tmp_path),
        "week",
        tmp_path / "cost",
        confirm=lambda plan: reviewed.append(plan) or True,
    )
    assert result["status"] == "cost_limit"
    assert reviewed == []
