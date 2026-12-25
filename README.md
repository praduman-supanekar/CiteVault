# CiteVault v1.1.0 — Hybrid RAG + Automated LLM Evaluation Engine

[![CiteVault CI](https://github.com/praduman-supanekar/CiteVault/actions/workflows/ci.yml/badge.svg)](https://github.com/praduman-supanekar/CiteVault/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/Tests-42%2F42%20Passing-22c55e?style=flat-square)](tests/test_citevault.py)
[![RAG Eval](https://img.shields.io/badge/Golden%20Eval-20%20Questions%20(Recall%2FMRR%2FFaithfulness)-0ea5e9?style=flat-square)](#automated-evaluation-metrics)
[![Zero Dependencies](https://img.shields.io/badge/Core%20Dependencies-Python%203.9%2B%20Stdlib-6366f1?style=flat-square)](#quickstart)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981?style=flat-square)](LICENSE)

> **🚧 Status: Active Development (v1.1.0)** — CiteVault is actively developed and verified in CI on deterministic offline benchmarks (`42/42` tests + 20-question Golden Eval). Live LLM provider evals (Gemini / Groq / Ollama) depend on external API keys and continue to be expanded.

**CiteVault** is a zero-dependency, SQLite-backed **Hybrid RAG (Retrieval-Augmented Generation) and Automated Evaluation Engine** engineered for **strict inline citations**, **zero-hallucination abstention**, and **measurable retrieval & generation quality** — built to run anywhere from Android Termux to Docker / Oracle Always Free VM on a **₹0 budget**.

## Architecture

```mermaid
flowchart LR
    A["Documents (.md / .txt / code)"] --> B["Structure-Aware Chunker"]
    B --> C["SQLite Storage + BM25 Index"]
    B --> D["Dense Vector Embeddings"]
    Q["User Question"] --> C
    Q --> D
    C --> E["Reciprocal Rank Fusion (k=60) + Reranker"]
    D --> E
    E --> F["Strict Citation Generator (Gemini / Groq / Ollama / Offline)"]
    F --> G["Auto-Eval Engine (Recall@K, MRR, Faithfulness, Hallucination, P95)"]
```

## Core Capabilities

1. **Structure-Aware Chunking (`citevault/chunker.py`)**: Preserves Markdown headings, line ranges, and sliding-window word overlap with deterministic citation IDs (`doc_id#c001`).
2. **True Hybrid Search + Reranking (`citevault/hybrid_index.py`)**:
   - **Sparse Retrieval**: Okapi BM25 lexical scoring (`k1=1.5, b=0.75`) for exact identifiers, error codes, and numbers.
   - **Dense Retrieval**: Normalized cosine similarity (Gemini `text-embedding-004` or deterministic local word + char-3gram hashed embeddings for zero-API CI).
   - **Fusion & Reranking**: Reciprocal Rank Fusion (`RRF, k=60`) plus query-coverage, exact-phrase, and heading-overlap boosts.
3. **Strict Inline Citations & Abstention (`citevault/generator.py`)**:
   - Every factual claim carries an exact `[doc_id#c001]` citation.
   - Unanswerable questions trigger explicit `INSUFFICIENT_EVIDENCE` abstention instead of hallucinating.
   - Supports **Google Gemini** (`gemini-2.5-flash`), **Groq** (`openai/gpt-oss-120b`), **Ollama** (`llama3.2`), and an offline extractive mode.
4. **Automated RAG Eval Suite (`citevault/evaluator.py`)**:
   - **Retrieval**: `Recall@K`, `MRR` (Mean Reciprocal Rank).
   - **Generation**: `Citation Precision`, `Faithfulness Score`, `Hallucination Rate`, and `Unanswerable Refusal Accuracy`.
   - **Performance**: End-to-end `P50` and `P95` latency in milliseconds.
5. **Live Web Dashboard & REST API (`citevault/server.py`)**: Built-in dark-mode UI (`/`) plus `/api/ingest`, `/api/query`, `/api/eval`, and `/api/health`.

## Quickstart

```bash
# 1. Run all 42 automated unit & integration tests
python3 -m unittest discover -s tests -v

# 2. Run the 20-question Golden RAG Eval Benchmark (offline deterministic mode)
python3 -m citevault.cli eval --docs evals/sample_docs --dataset evals/golden_dataset.json

# 3. Launch the Live Interactive Web UI & REST API
python3 -m citevault.cli serve --port 8080
# Open http://127.0.0.1:8080 in your browser
```

### Enable Live Free LLM Generation (Optional)
```bash
# Option A: Google Gemini Free Tier
export CITEVAULT_PROVIDER=gemini
export CITEVAULT_API_KEY="YOUR_GEMINI_KEY"

# Option B: Groq Free Tier
export CITEVAULT_PROVIDER=groq
export CITEVAULT_API_KEY="YOUR_GROQ_KEY"

# Option C: 100% Offline Ollama
export CITEVAULT_PROVIDER=ollama

python3 -m citevault.cli serve --port 8080
```

## Automated Evaluation Metrics

Run `python3 -m citevault.cli eval` on the bundled 20-question Golden Dataset (15 answerable technical questions + 5 unanswerable near-miss anti-hallucination traps):

- **Recall@4**: Measures whether the true source appears in the top-4 hybrid hits.
- **MRR**: Measures average reciprocal rank of the true source.
- **Citation Precision**: Verifies 100% of cited `[chunk_id]` tags exist in retrieved context.
- **Unanswerable Refusal Accuracy**: Verifies 100% clean `INSUFFICIENT_EVIDENCE` refusal on out-of-domain trap questions.
- **Latency (`P50` / `P95`)**: Tracked automatically on every CI run.


### Retrieval Ablation Results (20-Question Offline Benchmark)

Run `python3 -m citevault.cli eval --ablation --markdown` to reproduce:

| Retrieval Mode | Recall@4 | MRR | Citation Precision | Refusal Accuracy | P95 Latency |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 100.0% | 0.9667 | 100.0% | 100.0% | 4.15 ms |
| `dense` | 100.0% | 0.9000 | 100.0% | 100.0% | 4.41 ms |
| `hybrid` | 100.0% | 0.9667 | 100.0% | 100.0% | 4.57 ms |

## Known Limitations & Failure Modes

- **Local Hashed Embeddings**: Offline char-3gram hashed vectors are fast and zero-dependency, but they do not capture deep semantic synonyms as well as neural embeddings (which is why `dense`-only MRR trails `bm25`/`hybrid`).
- **Offline Extractive Mode**: Without an LLM API key (`GEMINI` / `GROQ` / `OLLAMA`), answers are strictly extracted sentences rather than synthesized prose.
- **Scale**: Designed for local/small-to-medium corpora (hundreds to low thousands of chunks in SQLite), not multi-million-document distributed clusters.

## Repository Layout

```text
CiteVault/
├── citevault/
│   ├── chunker.py         # Structure-aware overlapping chunker
│   ├── hybrid_index.py    # BM25 + Dense Vector + RRF + Reranker (SQLite)
│   ├── generator.py       # Strict citation generator (Gemini/Groq/Ollama/Offline)
│   ├── evaluator.py       # Recall@K, MRR, Faithfulness, Hallucination & P95
│   ├── server.py          # Live Web UI + REST API
│   └── cli.py             # CLI (ingest, query, eval, serve)
├── evals/
│   ├── sample_docs/       # Grounded technical corpus
│   └── golden_dataset.json# 20-question eval benchmark (15 answerable + 5 traps)
├── tests/
│   └── test_citevault.py  # 42 automated unit & integration tests
├── .github/workflows/ci.yml
├── Dockerfile
├── CHANGELOG.md
└── LICENSE
```

## License

MIT License — built by [Praduman Supanekar](https://github.com/praduman-supanekar).
