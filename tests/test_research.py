import json

import numpy as np

from agent_project.llm import MockClient
from agent_project.research_mode.evaluate_research import create_output_directory
from agent_project.research_mode.research import citations_valid, run_research
from agent_project.research_mode.retrieval import build_index, load_chunks


def decision(action, text="", query="", citations=None):
    return {
        "text": None,
        "tool_calls": [
            {
                "id": "1",
                "name": "decide_next",
                "arguments": json.dumps(
                    {
                        "action": action,
                        "text": text,
                        "query": query,
                        "citations": citations or [],
                    }
                ),
            }
        ],
        "usage": {"cost": 0.001},
        "model": "mock",
        "provider": "mock",
        "latency_ms": 1,
    }


class FakeIndex:
    def __init__(self):
        self.queries = []

    def search(self, query, limit=3):
        self.queries.append(query)
        if query == "better query":
            return [
                {
                    "id": "paper#2",
                    "title": "Paper",
                    "section": "Results",
                    "document": "paper.md",
                    "text": "Evidence.",
                    "score": 0.9,
                }
            ]
        return [
            {
                "id": "paper#1",
                "title": "Paper",
                "section": "Scope",
                "document": "paper.md",
                "text": "Not enough detail.",
                "score": 0.4,
            }
        ]


def test_search_retry_and_citation(tmp_path):
    index = FakeIndex()
    model = MockClient(
        [
            decision("search", query="better query"),
            decision("answer", text="A supported answer.", citations=["paper#2"]),
        ]
    )
    result = run_research(model, index, "Question", tmp_path / "trace.jsonl")
    assert index.queries == ["Question", "better query"]
    assert result["status"] == "answer"
    assert "paper#2" in result["answer"]


def test_missing_evidence(tmp_path):
    index = FakeIndex()
    result = run_research(
        MockClient([decision("abstain", text="Evidence is missing.")]),
        index,
        "Unknown question",
        tmp_path / "abstain",
    )
    assert result["status"] == "abstain"


def test_invalid_citation(tmp_path):
    index = FakeIndex()
    result = run_research(
        MockClient([decision("answer", text="Claim", citations=["fake#1"])] * 2),
        index,
        "Question",
        tmp_path / "invalid",
    )
    assert result["status"] == "abstain"
    assert "Claim" not in result["answer"]
    assert not citations_valid(["fake#1"], result["evidence"])


def test_citation_retry(tmp_path):
    class CorrectingClient:
        def __init__(self):
            self.turn = 0

        def complete(self, messages, tools=None):
            self.turn += 1
            if self.turn == 1:
                return decision("answer", text="No personal records are available.")
            payload = json.loads(messages[-1]["content"])
            assert "abstain" in payload["validation_feedback"]
            return decision(
                "abstain", text="I don't have your past bench press record."
            )

    result = run_research(
        CorrectingClient(), FakeIndex(), "How much did I bench?", tmp_path / "trace"
    )
    assert result["status"] == "abstain"
    assert "bench press record" in result["answer"]
    assert result["steps"] == 2
    assert result["cost"] == 0.002


def test_citation_retry_fails(tmp_path):
    model = MockClient([decision("answer", text="An unsupported claim.")] * 2)
    result = run_research(model, FakeIndex(), "Question", tmp_path / "trace")
    assert result["status"] == "abstain"
    assert "unsupported claim" not in result["answer"].lower()
    assert result["steps"] == 2


def test_evaluation_output_is_unique(tmp_path):
    first = create_output_directory(tmp_path)
    (first / "report.json").write_text("original", encoding="utf-8")
    second = create_output_directory(tmp_path)
    assert first != second
    assert (first / "report.json").read_text(encoding="utf-8") == "original"


def test_retrieval_and_cache(tmp_path):
    documents = tmp_path / "docs"
    documents.mkdir()
    (documents / "first.md").write_text(
        "# Paper\n\n## Strength\n\nStrength text.\n\n## Frequency\n\nFrequency text."
    )

    class FakeEmbeddings:
        calls = 0

        def embed(self, texts):
            self.calls += 1
            return iter([np.array([1.0, 0.0]), np.array([0.0, 1.0])])

        def query_embed(self, query):
            return iter([np.array([0.0, 1.0])])

    embeddings = FakeEmbeddings()
    chunks = load_chunks(documents)
    assert [c["section"] for c in chunks] == ["Strength", "Frequency"]
    index = build_index(documents, tmp_path / "cache", embeddings)
    assert index.search("weekly frequency", limit=1)[0]["id"] == "first#2"
    build_index(documents, tmp_path / "cache", embeddings)
    assert embeddings.calls == 1
