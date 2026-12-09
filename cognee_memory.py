"""Optional Cognee-backed retrieval, as an alternative to the Chroma index.

Build the graph once (after ingest.py):   python cognee_memory.py build
Try a query:                              python cognee_memory.py "how is a route registered"
Use it in the agent:                      RETRIEVAL=cognee python cli.py   (or RETRIEVAL=both)

Cognee data lives in ./.cognee (git-ignored). Cognee is an optional dependency:
pip install -r requirements-cognee.txt
"""
import asyncio
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
# Cognee reads LLM_API_KEY; reuse the key this project already uses.
os.environ.setdefault("LLM_API_KEY", os.getenv("OPENAI_API_KEY", ""))
os.environ.setdefault("EMBEDDING_API_KEY", os.environ["LLM_API_KEY"])

import cognee  # noqa: E402
from cognee import SearchType  # noqa: E402

CHUNKS_FILE = "chunks.json"
DATASET = "target_repo"
DATA_DIR = Path(".cognee").resolve()

cognee.config.system_root_directory(str(DATA_DIR / "system"))
cognee.config.data_root_directory(str(DATA_DIR / "data"))

# One long-lived loop: Cognee's async DB engines are bound to the loop that
# created them, so a fresh asyncio.run() per tool call can break on call two.
_loop = asyncio.new_event_loop()


def _run(coro):
    return _loop.run_until_complete(coro)


def file_documents(chunks):
    """One document per source file, built from top-level chunks only.
    Class chunks already contain their methods' source, so adding method
    chunks too would feed every method to Cognee twice."""
    by_file = defaultdict(list)
    for c in chunks:
        if "." not in c["qualname"]:
            by_file[c["file"]].append(c)
    docs = {}
    for file, items in by_file.items():
        parts = [f"# File: {file}"]
        for c in sorted(items, key=lambda c: c["start_line"]):
            parts.append(f"## {c['type']} {c['qualname']} ({file}:{c['start_line']}-{c['end_line']})\n"
                         f"{c.get('source') or ''}")
        docs[file] = "\n\n".join(parts)
    return docs


async def _build():
    chunks = json.loads(Path(CHUNKS_FILE).read_text(encoding="utf-8"))
    docs = file_documents(chunks)
    print(f"{len(chunks)} chunks -> {len(docs)} file documents")
    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)
    for text in docs.values():
        await cognee.add(text, dataset_name=DATASET)
    print("Running cognify (LLM entity/relationship extraction; takes a while, costs tokens)...")
    await cognee.cognify(datasets=[DATASET])
    print(f"Done. Graph stored in {DATA_DIR}")


def _text(x):
    """Flatten whatever Cognee returns (dicts, objects, lists) into plain text.
    str() on a dict would escape newlines, so unpack it instead."""
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        for key in ("search_result", "text"):
            if key in x:
                return _text(x[key])
        return "\n".join(_text(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return "\n".join(_text(i) for i in x)
    if hasattr(x, "search_result"):
        return _text(x.search_result)
    return str(x)


def cognee_search(query, k=5, mode="graph"):
    """Return Cognee's retrieved context only (no Cognee-generated answer),
    so the agent's own model does the reasoning, same as with Chroma.
    Not truncated here: Cognee packs all retrieved nodes into one result,
    so cutting it would drop most of them (agent.py caps tool output anyway)."""
    query_type = SearchType.GRAPH_COMPLETION if mode == "graph" else SearchType.CHUNKS
    results = _run(cognee.search(
        query_text=query,
        query_type=query_type,
        datasets=[DATASET],
        top_k=k,
        only_context=True,
    ))
    return [{"context": _text(r)} for r in results]


TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "graph_search",
        "description": "Search a knowledge graph built from the codebase (entities like classes, "
                       "functions and their relationships). Good for 'how does X relate to Y' questions.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Natural language question"}},
            "required": ["query"],
        },
    },
}


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        _run(_build())
    else:
        q = " ".join(sys.argv[1:]) or "how is a route registered"
        for r in cognee_search(q):
            print(r["context"][:1500], "\n---")
