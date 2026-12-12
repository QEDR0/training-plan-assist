Eryk Zając s481246
## Project Brief

- **Project title:** Training Plan Assistant
- **Intended user:** Person looking for a general strength
  training plan using their available equipment and preferences.
- **Problem and primary task:** Create a strength training session or weekly plan based on the user goals, experience, equipment and available time.
- **Why an agent is appropriate:** The agent can inspect a profile and exercise catalogue, then change its next action based on results.
- **Project data:** A fictional example user profile, exercise catalogue, summaries of training research.
- **Tools:** Read the profile and exercises. Save, read and delete local plans. Deleting a plan requires confirmation.
- **Research:** Searches the document summaries and answer with citations, or mention when evidence is insufficient. Research runs separately from rest of chat conversation
- **Visual input:** Reads a plan from an image and show it for user approval before saving. Ask for clarification when given fields are unclear.
- **Success criteria:** Propose a suitable session or plan using available equipment, respond to missing information and keep runs bounded and testable.
- **Non-goals and safety boundaries:** The assistant does not diagnose injuries or provide rehabilitation or nutritional advice.

## Commands
Run from the project root. Add your OpenRouter key and model name to `.env`. Never commit or share the key.

```bash
# First-time setup 
uv sync --locked
cp -n .env.example .env

# Interactive chat (recommended)
uv run python -m agent_project.agent 
# Or single request:
uv run python -m agent_project.agent "Suggest a session using my example profile"

# Research question
#In chat use /research <question> 
# Or single request:
uv run python -m agent_project.agent --research "How does volume influence hypertrophy?"

#Image Import
#In chat use /import <image> <plan_name>` or `exit`.
#A filename alone is looked up in data/plan_pictures/, paths are also accepted for single requests:
uv run python -m agent_project.image_import.import_plan data/plan_pictures/weekly_plan.png --name imported_plan

# MCP server (from MCP client)
uv run python -m agent_project.mcp_server

# Tests and checks
uv run pytest
uv run ruff check

# Evaluations 
uv run python -m agent_project.research_mode.evaluate_research
uv run python -m agent_project.research_mode.evaluate_research --live
uv run python -m agent_project.image_import.evaluate_image --live
```

## Lab 1: Agent loop

The agent reads a fictional profile and exercise catalogue, selects tools, records its decisions in `traces/`. Runs stop after 12 steps or when the reported cost reaches USD 0.10. Chat history lasts only for the current session.

## Lab 2: Tools and MCP

Plans are stored in `data/training_plans/` and ignored by Git. Existing plans cannot be overwritten, and deletion requires confirmation. The local MCP server exposes exercise search and plan through the same functions.

```mermaid
flowchart LR
    User --> Agent
    Agent -->|proposes actions| Checks[Python validation]
    User -->|confirms deletion| Checks
    MCP[MCP client] --> Server[MCP server]
    Server --> Functions[Shared functions]
    Checks --> Functions
    Functions --> Data[Local data]
```

## Lab 3: Research

FastEmbed indexes the summaries in `data/research_documents/`. Its first run downloads a local model. LangGraph can search again, answer with checked source IDs, ask a question or abstain. Research runs separately from chat history. Questions, results and the evaluation review are in `data/research_questions.json` and `evidence/lab3/`.

## Lab 4: Image import

The agent reads a plan from an image and shows it for confirmation before saving. If details are unclear, it asks for clarification before continuing. Image import runs separately from chat history. Fixed cases and results are in `data/plan_pictures/` and `evidence/lab4/`.

```mermaid
flowchart LR
    Image --> Model
    Model -->|proposes action| Checks[Python validation]
    Checks -->|preview| User
    User -->|confirms| Checks
    Checks -->|approved plan| Storage[Local plan storage]
```
