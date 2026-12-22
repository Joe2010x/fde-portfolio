# fde-portfolio — RAG + tool-calling agent + MCP server + evals

A small, **zero-dependency** Python reference project showing applied-AI engineering:
retrieval over real documents, a bounded tool-calling agent with citations and abstention,
an MCP stdio server, and a reproducible eval harness. Built to be read in 10 minutes and
extended into a production pattern (swap BM25 for a vector store, add auth, add CI).

**Live overview page:** https://joe2010x.github.io/fde-portfolio/

```
docs (.md/.txt) ──► corpus.py (heading-aware chunking)
                         │
                         ▼
                   retrieve.py (BM25 index, source citations)
                    │              │
          agent.py (tool loop)   mcp_server.py (stdio JSON-RPC)
          search_docs / fetch_doc   search_docs / answer_question
                    │
                    ▼
              evals.py (hit@3, MRR, answer accuracy, abstention)
```

## Quickstart

```bash
python3 -m unittest discover -s tests -v     # 12 tests, no deps
python3 -m fde_portfolio.cli search "webhook retries" -k 2
python3 -m fde_portfolio.cli ask "How long are idempotency keys kept?" --offline
export DEEPSEEK_API_KEY=...                  # or keep it in ~/.hermes/.env
python3 -m fde_portfolio.cli ask "When is the blameless post-incident review due?"
python3 -m fde_portfolio.cli eval --llm
```

Any OpenAI-compatible endpoint works: set `LLM_BASE_URL` (default
`https://api.deepseek.com/v1`, model `deepseek-flash`). With no key the agent falls back to
an extractive, citation-only answer so the demo still runs offline.

## Eval results (9 cases: 7 answerable + 2 unanswerable)

```
retrieval_hit@3  1.0
MRR              1.0
answer_accuracy  1.0   (LLM answers contain every required fact)
abstain_accuracy 1.0   (both unanswerable questions -> "Not found in the documents.")
```

The eval set lives in `evals/eval_set.jsonl` (`question`, `doc`, `must_include`,
`answerable`). Retrieval metrics run offline; `--llm` adds groundedness and abstention
checks. Re-run it after any prompt/retrieval change — that is the point of the repo.

## MCP server

`python3 -m fde_portfolio.mcp_server [docs_dir]` speaks MCP over stdio
(newline-delimited JSON-RPC): `initialize`, `ping`, `tools/list`, `tools/call`.
Tools: `search_docs {query, k}`, `answer_question {question}`.

Claude Desktop / Claude Code config:

```json
{
  "mcpServers": {
    "fde-portfolio": {
      "command": "python3",
      "args": ["-m", "fde_portfolio.mcp_server", "/absolute/path/to/docs"],
      "cwd": "/absolute/path/to/fde-portfolio"
    }
  }
}
```

Tested with a raw stdio round-trip in `tests/test_portfolio.py::TestMCP::test_stdio_roundtrip`.

## Design notes

- **Grounded + honest**: the system prompt forces `[n]` citations and an exact abstain
  string; the eval checks both, so "confident wrong answers" fail the suite.
- **Bounded agent**: max 4 tool steps, then a forced summary; unknown tools return an error
  string to the model instead of crashing the loop.
- **Deterministic retrieval**: BM25 with a tiny plural normaliser keeps tests fast and
  reproducible; swap in embeddings behind the same `search(query, k) -> list[Hit]` interface.
- **No dependencies** so it runs anywhere (CI, laptop, container) with `python3` alone.

## Extending (next steps)

1. Vector/hybrid retrieval behind `BM25Index.search`.
2. Streaming responses + token/cost accounting.
3. HTTP transport for the MCP server (SSE) and tool auth.
4. CI workflow running `unittest` + offline eval on every push.
5. A second agent tool that calls a real API (e.g. ticket lookup) to show tool integration.
