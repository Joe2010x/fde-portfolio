"""fde-portfolio: a small, dependency-free applied-AI reference project.

Modules:
  corpus      — load docs, markdown-aware chunking
  retrieve    — BM25 index with source citations
  llm         — DeepSeek (OpenAI-compatible) client over urllib
  agent       — tool-calling loop (search_docs + fetch_doc)
  mcp_server  — stdio MCP server exposing the retrieval tools
  cli         — search / ask / mcp / eval entrypoints
"""
__version__ = "0.1.0"
