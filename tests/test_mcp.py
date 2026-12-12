import json
import subprocess
import sys


def test_mcp_server_over_stdio():
    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "1"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "search_exercises",
                "arguments": {"available_equipment": [], "muscle": "quadriceps"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "delete_plan", "arguments": {"name": "week"}},
        },
    ]
    process = subprocess.run(
        [sys.executable, "-m", "agent_project.mcp_server"],
        input="".join(json.dumps(r) + "\n" for r in requests),
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    replies = [json.loads(line) for line in process.stdout.splitlines()]
    assert len(replies) == 4
    assert replies[0]["result"]["protocolVersion"] == "2025-03-26"
    assert {t["name"] for t in replies[1]["result"]["tools"]} == {
        "search_exercises",
        "read_plan",
    }
    result = json.loads(replies[2]["result"]["content"][0]["text"])
    assert any(e["name"] == "Bodyweight Squat" for e in result["exercises"])
    assert replies[3]["error"]["code"] == -32602
