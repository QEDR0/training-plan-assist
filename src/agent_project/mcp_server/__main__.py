"""Local MCP server for standard input and output."""

import json
import sys

from agent_project.agent import execute_tool
from agent_project.plans import PlanNameArgs
from agent_project.tools import SearchExercisesArgs

TOOLS = [
    {
        "name": "search_exercises",
        "description": "Search exercises by equipment, movement or muscle.",
        "inputSchema": SearchExercisesArgs.model_json_schema(),
    },
    {
        "name": "read_plan",
        "description": "Read a saved weekly training plan by name.",
        "inputSchema": PlanNameArgs.model_json_schema(),
    },
]


def handle_request(request: dict) -> dict | None:
    """Handle the small MCP subset needed by this read-only server."""
    if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid request"},
        }
    if "id" not in request:
        return None
    request_id = request["id"]
    method = request.get("method")
    params = request.get("params", {})
    if not isinstance(params, dict):
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32602, "message": "Invalid params"},
        }
    if method == "initialize":
        versions = {"2024-11-05", "2025-03-26", "2025-06-18"}
        requested = params.get("protocolVersion")
        result = {
            "protocolVersion": requested if requested in versions else "2025-03-26",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "training-plan-assistant", "version": "1.0.0"},
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments", {})
        if not isinstance(name, str) or name not in {tool["name"] for tool in TOOLS}:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32602, "message": "Unknown tool"},
            }
        output = execute_tool(name, json.dumps(arguments))
        result = {
            "content": [{"type": "text", "text": json.dumps(output)}],
            "isError": output.get("status") == "error",
        }
    else:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32601, "message": "Method not found"},
        }
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def main() -> None:
    for line in sys.stdin:
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            reply = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error"},
            }
        else:
            reply = handle_request(request)
        if reply is not None:
            print(json.dumps(reply, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
