"""Dependency-free test suite: python3 -m unittest discover -s tests -v"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fde_portfolio.agent import answer_question  # noqa: E402
from fde_portfolio.corpus import load_docs  # noqa: E402
from fde_portfolio.evals import run as run_eval  # noqa: E402
from fde_portfolio.mcp_server import handle, serve  # noqa: E402
from fde_portfolio.retrieve import BM25Index, default_index, tokenize  # noqa: E402


class TestCorpusAndRetrieval(unittest.TestCase):
    def test_chunks_have_doc_and_heading(self):
        chunks = load_docs()
        self.assertGreaterEqual(len(chunks), 10)
        self.assertTrue(all(c.doc.endswith(".md") and c.heading and c.text for c in chunks))
        self.assertTrue(any("Idempotency" in c.text for c in chunks))

    def test_tokenize_normalises_plurals_and_stops(self):
        toks = tokenize("How are the webhook events signed?")
        self.assertNotIn("the", toks)
        self.assertIn("event", toks)

    def test_search_returns_cited_hits(self):
        idx = default_index()
        hits = idx.search("Idempotency-Key payments kept how long", k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0].rank, 1)
        self.assertEqual(hits[0].chunk.doc, "billing_api.md")
        self.assertTrue(any("24 hours" in h.chunk.text for h in hits))

    def test_context_is_truncated(self):
        idx = default_index()
        ctx = idx.context("payments", k=4, max_chars=200)
        self.assertLessEqual(len(ctx), 400)
        self.assertIn("[1]", ctx)


class TestAgent(unittest.TestCase):
    def test_offline_extractive_fallback(self):
        res = answer_question("How are webhooks signed?", chat_fn=None)
        self.assertTrue(res.citations)
        self.assertTrue(res.answer.startswith("[1]"))

    def test_tool_loop_calls_search_then_answers(self):
        calls = []

        def fake_chat(messages, tools=None, **kw):
            calls.append((messages, tools))
            if len(calls) == 1:
                return {"content": "", "tool_calls": [{
                    "id": "t1", "type": "function",
                    "function": {"name": "search_docs",
                                 "arguments": json.dumps({"query": "dead letter replay", "k": 2})}}]}
            # after receiving the tool result, check the transcript contains it
            self.assertTrue(any(m.get("role") == "tool" and "acme-msg replay" in m.get("content", "")
                                for m in messages))
            return {"content": "Replay with `acme-msg replay --queue notify.dead --id <id>` [1]."}

        res = answer_question("How do I replay dead letters?", chat_fn=fake_chat)
        self.assertEqual(len(calls), 2)
        self.assertIn("acme-msg replay", res.answer)
        self.assertTrue(any(s.get("role") == "tool" and s.get("name") == "search_docs"
                            for s in res.steps))

    def test_unknown_tool_and_step_budget(self):
        calls = []

        def bad_chat(messages, tools=None, **kw):
            calls.append(tools)
            if tools is None:  # final summarise call
                return {"content": "Done [no sources]."}
            return {"content": "", "tool_calls": [{
                "id": "x", "type": "function",
                "function": {"name": "nope", "arguments": "{}"}}]}

        res = answer_question("anything", chat_fn=bad_chat, max_steps=2)
        self.assertEqual(len(res.steps), 2)
        self.assertEqual(res.answer, "Done [no sources].")
        self.assertEqual(len(calls), 3)


class TestMCP(unittest.TestCase):
    def setUp(self):
        self.index = default_index()

    def test_initialize_and_tools_list(self):
        init = handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}, self.index)
        self.assertEqual(init["result"]["serverInfo"]["name"], "fde-portfolio")
        self.assertIn("tools", init["result"]["capabilities"])
        self.assertIsNone(handle({"jsonrpc": "2.0", "method": "notifications/initialized"}, self.index))
        tl = handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, self.index)
        self.assertEqual({t["name"] for t in tl["result"]["tools"]}, {"search_docs", "answer_question"})

    def test_tools_call_search_and_unknown(self):
        r = handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                    "params": {"name": "search_docs", "arguments": {"query": "webhook signature", "k": 2}}},
                   self.index)
        text = r["result"]["content"][0]["text"]
        self.assertIn("billing_api.md", text)
        bad = handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                      "params": {"name": "nope", "arguments": {}}}, self.index)
        self.assertTrue(bad["result"]["isError"])
        err = handle({"jsonrpc": "2.0", "id": 5, "method": "bogus/method"}, self.index)
        self.assertEqual(err["error"]["code"], -32601)

    def test_stdio_roundtrip(self):
        lines = "\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                        "params": {"name": "search_docs",
                                   "arguments": {"query": "rate limit", "k": 1}}}),
        ]) + "\n"
        p = subprocess.run([sys.executable, "-m", "fde_portfolio.mcp_server"],
                           input=lines, capture_output=True, text=True, cwd=str(ROOT), timeout=30)
        self.assertEqual(p.returncode, 0, p.stderr)
        out = [json.loads(x) for x in p.stdout.splitlines() if x.strip()]
        self.assertEqual(len(out), 3)  # notification produces no response
        self.assertEqual(out[0]["result"]["serverInfo"]["version"], "0.1.0")
        self.assertEqual(out[2]["id"], 3)
        self.assertIn("429", out[2]["result"]["content"][0]["text"])


class TestEval(unittest.TestCase):
    def test_offline_eval_metrics(self):
        rep = run_eval(use_llm=False)
        self.assertGreaterEqual(rep["cases"], 8)
        self.assertGreaterEqual(rep["retrieval_hit@3"], 0.7)
        self.assertGreater(rep["mrr"], 0.5)
        self.assertIsNone(rep["answer_accuracy"])

    def test_eval_with_fake_llm_answer_checks(self):
        # Deterministic fake: answers from the top chunk, or abstains when nothing matches.
        def fake_chat(messages, tools=None, **kw):
            q = messages[1]["content"] if len(messages) > 1 else ""
            idx = default_index()
            hits = idx.search(q, k=1)
            if not hits or hits[0].score < 1.0:
                return {"content": "Not found in the documents."}
            return {"content": hits[0].chunk.text}

        rep = run_eval(use_llm=True, chat_fn=fake_chat)
        self.assertIsNotNone(rep["answer_accuracy"])
        self.assertIsNotNone(rep["abstain_accuracy"])


if __name__ == "__main__":
    unittest.main()
