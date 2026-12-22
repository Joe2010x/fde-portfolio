"""Minimal MCP (Model Context Protocol) stdio server — newline-delimited JSON-RPC.

Exposes two tools backed by the local BM25 index:
  search_docs      {query, k} -> ranked chunks with sources
  answer_question  {question} -> grounded answer (LLM if key present, else extractive)

Run:  python -m fde_portfolio.mcp_server [docs_dir]
MCP client config (e.g. Claude Desktop / Claude Code):
  {"command": "python3", "args": ["-m", "fde_portfolio.mcp_server", "/path/to/docs"],
   "cwd": "/path/to/fde-portfolio"}
"""
from __future__ import annotations

import json
import sys

from .agent import answer_question
from .retrieve import default_index

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "fde-portfolio", "version": "0.1.0"}

TOOLS = [
    {
        "name": "search_docs",
        "description": "Search the document index; returns ranked chunks with file/heading sources.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "k": {"type": "integer", "minimum": 1, "maximum": 6, "default": 4},
            },
            "required": ["query"],
        },
    },
    {
        "name": "answer_question",
        "description": "Answer a question grounded in the documents, with citations. "
                       "Returns 'Not found in the documents.' when unsupported.",
        "inputSchema": {
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"],
        },
    },
]


def _result(req_id, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _error(req_id, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def handle(msg: dict, index) -> dict | None:
    """Handle one JSON-RPC message; returns a response dict or None for notifications."""
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        return _result(req_id, {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": SERVER_INFO,
        })
    if method in ("notifications/initialized", "notifications/cancelled"):
        return None
    if method == "ping":
        return _result(req_id, {})
    if method == "tools/list":
        return _result(req_id, {"tools": TOOLS})
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "search_docs":
            hits = index.search(str(args.get("query") or ""), k=int(args.get("k") or 4))
            text = "\n\n".join(
                f"[{h.rank}] {h.chunk.doc} :: {h.chunk.heading}\n{h.chunk.text}" for h in hits
            ) or "No results."
            return _result(req_id, {"content": [{"type": "text", "text": text}], "isError": False})
        if name == "answer_question":
            res = answer_question(str(args.get("question") or ""), index=index)
            cites = "\nSources:\n" + "\n".join(f"- {c}" for c in res.citations) if res.citations else ""
            return _result(req_id, {"content": [{"type": "text", "text": res.answer + cites}],
                                    "isError": False})
        return _result(req_id, {"content": [{"type": "text", "text": f"Unknown tool: {name}"}],
                                "isError": True})
    if req_id is None:
        return None
    return _error(req_id, -32601, f"Method not found: {method}")


def serve(docs_dir: str | None = None, stdin=None, stdout=None) -> int:
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    index = default_index(docs_dir)
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            resp = _error(None, -32700, "Parse error")
        else:
            try:
                resp = handle(msg, index)
            except Exception as e:  # never kill the server on one bad request
                resp = _error(msg.get("id"), -32603, f"Internal error: {e}")
        if resp is not None:
            stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            stdout.flush()
    return 0


if __name__ == "__main__":
    docs = sys.argv[1] if len(sys.argv) > 1 else None
    raise SystemExit(serve(docs))
