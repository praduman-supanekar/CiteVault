# CiteVault Changelog

## v1.0.0 (2026-12-23)
- Structure-aware Markdown/Code/Text chunker with sliding window overlap and deterministic `[doc_id#c001]` IDs.
- Hybrid Search Engine: Okapi BM25 + Dense Cosine Embeddings + Reciprocal Rank Fusion (`k=60`) + Cross-Signal Reranker.
- Strict Inline-Citation Generator with Gemini (`gemini-2.5-flash`), Groq (`openai/gpt-oss-120b`), Ollama (`llama3.2`), and deterministic offline extractive fallback + `INSUFFICIENT_EVIDENCE` abstention.
- Automated RAG Evaluation Engine (`Recall@K`, `MRR`, `Citation Precision`, `Faithfulness`, `Hallucination Rate`, `P50`/`P95` latency).
- Zero-dependency live Web UI + REST API (`/` + `/api/ingest`, `/api/query`, `/api/eval`, `/api/health`).
- 30 automated unit/integration tests + 15-question Golden RAG Eval Benchmark + GitHub Actions CI + Dockerfile.
