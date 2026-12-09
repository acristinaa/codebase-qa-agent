# codebase-qa-agent

A Q&A agent that answers questions about a real codebase, what a function does,
what calls it, and what would break if it changed. It combines semantic search
(RAG) over the code with discrete tools (file reading, dependency lookup), and
chains multiple tool calls to reason through a question rather than doing a single
retrieve-and-answer pass.

## How it works

1. **Ingest** — `ingest.py` walks the target repo and uses Python's `ast` module
   to extract every function, class, and method as a chunk (name, source, file,
   line range, docstring, imports), saved to `chunks.json`.
2. **Retrieval** — `embed.py` embeds each chunk with OpenAI `text-embedding-3-small`
   and stores the vectors in a local Chroma database. `search.py` embeds a query
   and returns the closest chunks.
3. **Tools** — `tools.py` exposes four functions the agent can call:
   `search_code` (semantic search), `read_file` (read a line range),
   `find_dependents` (grep for callers), and `find_definition` (find where a
   name is defined).
4. **Agent** — `agent.py` runs a tool-use loop with OpenAI function calling. The
   model decides which tools to call, chains them, and answers grounded in what
   the tools returned.
5. **Interface** — `cli.py` is an interactive prompt for asking questions.

## Setup

Requires Python 3.8+ and an API key from an LLM provider

```bash
# 1.Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your API key
# This project defaults to OpenAI so adjust the variable names if you swap providers
echo "OPENAI_API_KEY=sk-your-key-here" > .env
echo "OPENAI_MODEL=gpt-4o" >> .env

# 4. Clone a repo to analyze into target_repo/ (gitignored)
git clone --depth 1 https://github.com/pallets/flask.git target_repo
```

## Usage

Run the pipeline once to build the index:

```bash
python ingest.py     # parse target_repo/ -> chunks.json
python embed.py      # embed chunks -> chroma_db/
```

Then ask questions:

```bash
python cli.py
```
## Experiment: Cognee as a retrieval backend

Optional, on branch `feature/cognee-retrieval`. Tests whether [Cognee](https://www.cognee.ai/)'s
knowledge graph retrieves code better than the Chroma index. The default agent is unchanged.

```bash
pip install -r requirements-cognee.txt
python ingest.py && python embed.py      # as before
python cognee_memory.py build            # builds the graph in ./.cognee (LLM calls, costs tokens)

RETRIEVAL=cognee python cli.py           # search_code served by Cognee instead of Chroma
RETRIEVAL=both   python cli.py           # Chroma search_code + extra graph_search tool

python compare.py --n 30 --agent-questions 5   # A/B report in results/compare.md
```

`compare.py` needs no hand-written questions: retrieval queries come from docstrings, and
"what would break" ground truth comes from grepping the target repo. Cognee reads
`LLM_API_KEY`; if it is unset, `OPENAI_API_KEY` is used.

### Findings (Dec 2026)

**Verdict: not merged.** For this agent, Cognee did not beat the existing Chroma index,
and the graph mode was worse for finding code

Setup: Cognee 1.6.12, target repo Flask (432 chunks → 29 file documents → a graph of
518 nodes and about 1,140 edges), graph built with `gpt-4o-mini`, agent on `gpt-4o`

**Retrieval** (`compare.py --n 30`): the function's name is in the top 5 results, for queries
written from its docstring

| system | hits | rate |
|---|---|---|
| Chroma (existing) | 30/30 | 100% |
| Cognee, chunk search | 27/30 | 90% |
| Cognee, graph search | 23/30 | 77% |

- Cognee's chunk search is plain vector search, the same idea as Chroma, and it does slightly
  worse. Graph search does worse still: turning code into LLM-extracted entities loses detail
  that plain lookup needs
- The test favours Chroma, because its index is built from text that contains the same
  docstrings. Cognee's rates are an upper bound, because a name can also appear inside a
  caller's code. Even so, Cognee came out behind

**End to end** ("what would break if I changed X?", 2 questions, small sample): in both modes
the agent answered with `find_definition` and `find_dependents` (grep) and never called
`search_code`. The retrieval engine doesn't matter for impact questions, and the score
differences were the model answering differently from the same evidence

**Not tested:** relationship questions ("how does a request get from the WSGI entry point to a
view?"). This is where a graph could still help, and it would need hand-checked answers

**Bugs found on the way:** the first run scored Cognee at 3/10, wrongly. Cognee returns all
retrieved nodes as one block of text, and `cognee_memory.py` was cutting it to 3,000 characters
and mis-reading the result type. After the fix, chunk search went from 3/10 to 10/10

**Setup notes (macOS):**
- Cognee needs Python 3.10 or newer. On the system Python 3.9, pip only finds old 0.1.x versions
- The graph database needs OpenSSL 3: `brew install openssl@3`
- If `AWS_ACCESS_KEY_ID` is set, `cognee.add` tries S3 and fails without `s3fs`
- Building the graph sends the whole target repo to the LLM. Set `LLM_MODEL=gpt-4o-mini` in `.env`
