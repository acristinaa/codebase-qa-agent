"""A/B test: Chroma vs Cognee retrieval on target_repo/. The ground truth comes
from the code itself, so you don't write any questions.

Part 1, retrieval (cheap, embeddings only): for N documented public functions,
query with the docstring's first sentence (the function's own name removed).
Hit = the function's name appears in the top-k results.

Part 2, end to end (uses the chat model, costs more): "What would break if I
changed X?" for M functions. Truth = the non-test files that reference X
(grep, same as find_dependents). Score = share of those files the answer names.
Each question runs through the agent with RETRIEVAL=chroma and RETRIEVAL=cognee.

Prereqs: python ingest.py && python embed.py && python cognee_memory.py build
Run:     python compare.py --n 30 --agent-questions 5
Output:  results/compare.md and results/compare.json
"""
import argparse
import json
import random
import re
from pathlib import Path

from agent import run_agent
from cognee_memory import cognee_search
from search import search as chroma_search
from tools import find_dependents


def mentions(name, text):
    return re.search(rf"\b{re.escape(name)}\b", text) is not None


def retrieval_questions(chunks, n):
    pool, seen = [], set()
    for c in chunks:
        doc = (c.get("docstring") or "").strip()
        name = c["name"]
        if not doc or name.startswith("_") or name in seen:
            continue
        first = re.split(r"(?<=\.)\s|\n\s*\n", doc, maxsplit=1)[0].replace("\n", " ")
        first = re.sub(rf"\b{re.escape(name)}\b", "this", first)  # don't leak the answer
        if len(first.split()) >= 6:
            seen.add(name)
            pool.append({"query": first, "name": name, "qualname": c["qualname"]})
    random.shuffle(pool)
    return pool[:n]


def agent_questions(chunks, m):
    pool, seen = [], set()
    for c in chunks:
        name = c["name"]
        if name.startswith("_") or c["type"] == "class" or name in seen:
            continue
        seen.add(name)
        files = {d["file"] for d in find_dependents(name, max_results=500)
                 if "test" not in d["file"]}
        if 2 <= len(files) <= 6:
            pool.append({"name": name, "qualname": c["qualname"], "truth_files": sorted(files)})
    random.shuffle(pool)
    return pool[:m]


def run_retrieval(questions, k):
    systems = {
        "chroma": lambda q: " ".join(h["qualname"] for h in chroma_search(q, k=k)),
        "cognee_graph": lambda q: " ".join(r["context"] for r in cognee_search(q, k=k, mode="graph")),
        "cognee_chunks": lambda q: " ".join(r["context"] for r in cognee_search(q, k=k, mode="chunks")),
    }
    for i, q in enumerate(questions, 1):
        print(f"[retrieval {i}/{len(questions)}] {q['name']}")
        for s, fn in systems.items():
            try:
                q[s] = mentions(q["name"], fn(q["query"]))
            except Exception as e:  # keep going; record the failure
                q[s], q[s + "_error"] = False, str(e)
    return list(systems)


def run_agents(questions):
    modes = ("chroma", "cognee")
    for i, q in enumerate(questions, 1):
        question = f"What would break if I changed the signature of {q['qualname']}?"
        q["question"] = question
        for mode in modes:
            print(f"[agent {i}/{len(questions)}] {mode}: {question}")
            trace = []
            answer = run_agent(question, verbose=False, retrieval=mode, trace=trace) or ""
            found = [f for f in q["truth_files"] if Path(f).name in answer]
            q[mode] = {"answer": answer, "tool_calls": trace,
                       "recall": len(found) / len(q["truth_files"]), "found": found}
    return modes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30, help="retrieval questions")
    ap.add_argument("--agent-questions", type=int, default=5, help="end-to-end questions (0 to skip)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    random.seed(args.seed)

    chunks = json.loads(Path("chunks.json").read_text(encoding="utf-8"))
    rq = retrieval_questions(chunks, args.n)
    systems = run_retrieval(rq, args.k)
    aq = agent_questions(chunks, args.agent_questions) if args.agent_questions else []
    modes = run_agents(aq) if aq else ()

    out = ["# Chroma vs Cognee on target_repo\n",
           f"## Retrieval: hit@{args.k} over {len(rq)} docstring queries\n",
           "| system | hits | rate |", "|---|---|---|"]
    for s in systems:
        hits = sum(q[s] for q in rq)
        out.append(f"| {s} | {hits}/{len(rq)} | {hits / max(len(rq), 1):.0%} |")
    out.append("\nCaveat: Chroma results are function names, so a hit is a real hit. Cognee "
               "returns free text, where the name can also appear inside a caller's code, so "
               "its rate is an upper bound.\n")
    if aq:
        out += [f"## End to end: 'what would break' over {len(aq)} questions\n",
                "| mode | mean file recall | mean tool calls |", "|---|---|---|"]
        for m in modes:
            rec = sum(q[m]["recall"] for q in aq) / len(aq)
            calls = sum(len(q[m]["tool_calls"]) for q in aq) / len(aq)
            out.append(f"| {m} | {rec:.0%} | {calls:.1f} |")
        out.append("\nTruth is grep-based (like find_dependents), so it can include "
                   "same-named functions. Read a few answers in compare.json before trusting it.\n")
        for q in aq:
            out.append(f"- **{q['qualname']}** truth={q['truth_files']} | "
                       + " | ".join(f"{m}: {q[m]['recall']:.0%} via {q[m]['tool_calls']}" for m in modes))

    Path("results").mkdir(exist_ok=True)
    Path("results/compare.json").write_text(json.dumps({"retrieval": rq, "agent": aq}, indent=2))
    Path("results/compare.md").write_text("\n".join(out))
    print("\n" + "\n".join(out))


if __name__ == "__main__":
    main()
