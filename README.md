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
