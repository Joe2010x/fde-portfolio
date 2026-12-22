"""Tool-calling agent: retrieve-grounded answers with citations and abstention.

Flow: question -> LLM with two tools (search_docs, fetch_doc) -> tool results appended
as role=tool messages -> final answer or 'not in the documents'. Bounded to max_steps.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .retrieve import BM25Index, default_index

SYSTEM = (
    "You answer questions about the provided internal documents. Use the tools to search "
    "and read documents before answering. Cite every factual claim with [n] matching the "
    "search result numbers. If the documents do not contain the answer, reply exactly: "
    "'Not found in the documents.' Do not use outside knowledge. Be concise (<=120 words)."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search the document index and return the top matching chunks with sources.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "k": {"type": "integer", "description": "Number of results (1-6)", "default": 4},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_doc",
            "description": "Return every chunk of one document (by exact file name).",
            "parameters": {
                "type": "object",
                "properties": {"doc": {"type": "string"}},
                "required": ["doc"],
            },
        },
    },
]


@dataclass
class AgentResult:
    answer: str
    steps: list[dict] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)


def _tool_search(index: BM25Index, args: dict) -> tuple[str, list[str]]:
    q = str(args.get("query") or "")
    k = max(1, min(int(args.get("k") or 4), 6))
    hits = index.search(q, k=k)
    if not hits:
        return "No results.", []
    lines, cites = [], []
    for h in hits:
        lines.append(f"[{h.rank}] {h.chunk.doc} :: {h.chunk.heading}\n{h.chunk.text}")
        cites.append(f"{h.chunk.doc} :: {h.chunk.heading}")
    return "\n\n".join(lines), cites


def _tool_fetch(index: BM25Index, args: dict) -> tuple[str, list[str]]:
    doc = str(args.get("doc") or "")
    chunks = [c for c in index.chunks if c.doc == doc]
    if not chunks:
        names = sorted({c.doc for c in index.chunks})
        return f"Unknown document '{doc}'. Available: {', '.join(names)}", []
    text = "\n\n".join(f"## {c.heading}\n{c.text}" for c in chunks)
    return text, [f"{doc} (full)"]


def answer_question(question: str, chat_fn=None, index: BM25Index | None = None,
                    max_steps: int = 4) -> AgentResult:
    """Run the tool loop. `chat_fn` is an injected callable(messages, tools=...) -> message dict.

    With no chat_fn (no API key) it falls back to an extractive, retrieval-only answer.
    """
    index = index or default_index()
    if chat_fn is None:
        return _extractive_answer(question, index)

    messages: list[dict] = [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": question}]
    steps: list[dict] = []
    cites: list[str] = []
    for _ in range(max_steps):
        msg = chat_fn(messages, tools=TOOLS)
        calls = msg.get("tool_calls") or []
        if not calls:
            content = (msg.get("content") or "").strip()
            messages.append({"role": "assistant", "content": content})
            steps.append({"role": "assistant", "content": content})
            return AgentResult(content, steps, sorted(set(cites)))
        messages.append({"role": "assistant", "content": msg.get("content") or "",
                         "tool_calls": calls})
        for call in calls:
            fn = (call.get("function") or {})
            name = fn.get("name") or ""
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            if name == "search_docs":
                out, c = _tool_search(index, args)
            elif name == "fetch_doc":
                out, c = _tool_fetch(index, args)
            else:
                out, c = f"Unknown tool: {name}", []
            cites.extend(c)
            steps.append({"role": "tool", "name": name, "args": args, "result_chars": len(out)})
            messages.append({"role": "tool", "tool_call_id": call.get("id") or "",
                             "name": name, "content": out})
    # ran out of steps: force a grounded summary instead of looping
    messages.append({"role": "user", "content": "Summarise the answer now with citations."})
    msg = chat_fn(messages, tools=None)
    content = (msg.get("content") or "").strip()
    return AgentResult(content, steps, sorted(set(cites)))


def _extractive_answer(question: str, index: BM25Index) -> AgentResult:
    """Deterministic fallback with no LLM: quote the best chunk with its source."""
    hits = index.search(question, k=3)
    if not hits:
        return AgentResult("Not found in the documents.", [], [])
    best = hits[0]
    snippet = best.chunk.text.strip().replace("\n", " ")
    if len(snippet) > 420:
        snippet = snippet[:420].rsplit(" ", 1)[0] + " …"
    cites = [f"{h.chunk.doc} :: {h.chunk.heading}" for h in hits]
    return AgentResult(f"[1] {snippet}", [{"role": "extractive"}], cites)
