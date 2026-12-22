"""Reproducible eval: retrieval metrics + optional LLM answer checks.

Usage:  python -m fde_portfolio.evals [--llm] [--docs DIR] [--set FILE]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .agent import answer_question
from .llm import DeepSeekClient
from .retrieve import default_index

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SET = ROOT / "evals" / "eval_set.jsonl"
ABSTAIN = "not found in the documents"


def load_set(path: str | Path | None = None) -> list[dict]:
    p = Path(path) if path else DEFAULT_SET
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower())


def run(docs_dir: str | None = None, eval_set: str | None = None, use_llm: bool = False,
        chat_fn=None) -> dict:
    index = default_index(docs_dir)
    cases = load_set(eval_set)
    client = DeepSeekClient() if use_llm else None
    if use_llm and chat_fn is None:
        chat_fn = client.chat if client.available() else None
    rows = []
    rr_sum = 0.0
    judged = 0
    judged_hits = 0
    for c in cases:
        hits = index.search(c["question"], k=3)
        docs = [h.chunk.doc for h in hits]
        expected = c.get("doc") or ""
        if expected:
            rank = next((i + 1 for i, d in enumerate(docs) if d == expected), 0)
            rr_sum += (1.0 / rank) if rank else 0.0
            judged += 1
            judged_hits += 1 if rank else 0
        hit3 = (not expected) or (expected in docs)
        answer, cites = "", []
        if chat_fn is not None:
            res = answer_question(c["question"], chat_fn=chat_fn, index=index)
            answer, cites = res.answer, res.citations
        low = _norm(answer)
        abstained = ABSTAIN in low
        kw_hits = 0
        if c.get("answerable", True) and c.get("must_include") and answer:
            kw_hits = sum(1 for k in c["must_include"] if _norm(k) in low)
        rows.append({
            "question": c["question"],
            "expected_doc": expected,
            "top_docs": docs,
            "hit@3": hit3,
            "answer_ok": None if chat_fn is None or not c.get("answerable", True) or not c.get("must_include")
            else kw_hits == len(c["must_include"]),
            "abstain_ok": None if chat_fn is None or c.get("answerable", True) else abstained,
            "answer": answer[:300],
        })
    n = len(rows)
    retrieval_hit3 = judged_hits / judged if judged else 0.0
    mrr = rr_sum / judged if judged else 0.0
    answer_rows = [r for r in rows if r["answer_ok"] is not None]
    abstain_rows = [r for r in rows if r["abstain_ok"] is not None]
    return {
        "cases": n,
        "retrieval_hit@3": round(retrieval_hit3, 3),
        "mrr": round(mrr, 3),
        "answer_accuracy": round(sum(1 for r in answer_rows if r["answer_ok"]) / len(answer_rows), 3)
        if answer_rows else None,
        "abstain_accuracy": round(sum(1 for r in abstain_rows if r["abstain_ok"]) / len(abstain_rows), 3)
        if abstain_rows else None,
        "rows": rows,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="also run LLM answers (needs DEEPSEEK_API_KEY)")
    ap.add_argument("--docs", default=None)
    ap.add_argument("--set", dest="eval_set", default=None)
    args = ap.parse_args(argv)
    rep = run(args.docs, args.eval_set, use_llm=args.llm)
    for r in rep["rows"]:
        if not r["expected_doc"]:
            flag = "N/A "
        else:
            flag = "OK  " if r["hit@3"] else "MISS"
        print(f"{flag} hit@3={'Y' if r['hit@3'] else 'N'}  top={','.join(r['top_docs'])}  Q: {r['question']}")
        if r["answer"]:
            print(f"      ans_ok={r['answer_ok']} abstain_ok={r['abstain_ok']} :: {r['answer'][:120]}")
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
