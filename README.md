# LangGraph Book

Implementations and exercises from a LangGraph tutorial series. Notebooks progress from a single-node graph to a tool-using ReAct agent; `src/agents/` contains runnable versions of the same patterns as Python modules.

## Layout

```
src/
├── Hello_World.ipynb
├── Multiple_inputs.ipynb
├── Sequential_Agent.ipynb
├── Looping.ipynb / Looping _exercise.ipynb
├── Conditional_Agent.ipynb / Conditional_Agent_exercise.ipynb
└── agents/
    ├── agent_bot.py        # bare StateGraph + ChatOpenAI
    ├── memory_agent.py     # stateful conversation graph
    ├── ReAct.py            # @tool + ToolNode
    ├── Drafter.py          # tool that mutates module-level state
    └── RAG_Agent.py        # PDF → Chroma → retriever tool → agent
```

## Stack

- Python 3.14 (`.python-version`)
- `uv` for env + dependency management (`pyproject.toml`, `uv.lock`)
- `langgraph >= 1.2`, `langchain-openai`, `langchain-chroma`, `langchain-text-splitters`, `pypdf`
- LLM: `openrouter/free` via `ChatOpenAI(base_url=...)`
- Embeddings: `liquid/lfm-2.5-embedding-350m:free` (512-token context, 1024-dim)

## Setup

```bash
uv sync
cp .env.example .env   # then set OPENROUTER_API_KEY
```

## Run

```bash
uv run python src/agents/<agent>.py
```

Interactive agents read from stdin; `exit` / `quit` terminates. `RAG_Agent.py` reads `Stock_Market_Performance_2024.pdf` from the repo root and persists a Chroma index to `src/agents/`.

## Notes

- `.env` is gitignored; rotate the OpenRouter key if it has ever been committed or shared in a screenshot/log.
- `langchain-community` import emits a `DeprecationWarning` — package is being sunset in favor of standalone integrations.
- Chroma persistence (`chroma.sqlite3` + UUID dir) is regenerated on each fresh build; delete it to re-index.
- OpenRouter `:free` routes rotate. If you see 4xx from chat or embeddings, verify the model ID at [openrouter.ai/models](https://openrouter.ai/models) and update the constructor.
