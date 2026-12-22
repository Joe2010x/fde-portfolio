"""CLI: search | ask | mcp | eval."""
from __future__ import annotations

import argparse
import json

from .agent import answer_question
from .evals import run as run_eval
from .llm import DeepSeekClient
from .retrieve import default_index


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fde", description="fde-portfolio CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_search = sub.add_parser("search", help="BM25 search with sources")
    p_search.add_argument("query")
    p_search.add_argument("-k", type=int, default=4)
    p_search.add_argument("--docs", default=None)

    p_ask = sub.add_parser("ask", help="tool-calling agent answer (falls back to extractive)")
    p_ask.add_argument("question")
    p_ask.add_argument("--offline", action="store_true")
    p_ask.add_argument("--docs", default=None)

    p_mcp = sub.add_parser("mcp", help="run the stdio MCP server")
    p_mcp.add_argument("--docs", default=None)

    p_eval = sub.add_parser("eval", help="run the eval set")
    p_eval.add_argument("--llm", action="store_true")
    p_eval.add_argument("--docs", default=None)
    p_eval.add_argument("--set", dest="eval_set", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "search":
        idx = default_index(args.docs)
        hits = idx.search(args.query, k=args.k)
        for h in hits:
            print(f"[{h.rank}] {h.score:.2f}  {h.chunk.doc} :: {h.chunk.heading}")
            print("    " + h.chunk.text[:200].replace("\n", " "))
        if not hits:
            print("No results.")
        return 0
    if args.cmd == "ask":
        client = None if args.offline else DeepSeekClient()
        chat_fn = client.chat if (client and client.available()) else None
        res = answer_question(args.question, chat_fn=chat_fn, index=default_index(args.docs))
        print(res.answer)
        if res.citations:
            print("\nSources:")
            for c in res.citations:
                print(" -", c)
        return 0
    if args.cmd == "mcp":
        from .mcp_server import serve
        return serve(args.docs)
    if args.cmd == "eval":
        from .evals import main as evals_main
        argv2 = []
        if args.llm:
            argv2.append("--llm")
        if args.docs:
            argv2 += ["--docs", args.docs]
        if args.eval_set:
            argv2 += ["--set", args.eval_set]
        return evals_main(argv2)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
