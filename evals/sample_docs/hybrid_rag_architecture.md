# Hybrid Retrieval Architecture
CiteVault combines sparse Okapi BM25 lexical scoring with dense cosine vector similarity so both exact identifiers and conceptual queries retrieve the right passages.

# Reciprocal Rank Fusion and Reranking
Results from BM25 and dense vector search are merged using Reciprocal Rank Fusion (RRF) with constant k=60. A cross-signal reranker then adds boosts for query term coverage, exact phrase matches, and heading overlap.

# Strict Citation Enforcement
Every factual sentence in a CiteVault response must include a bracketed chunk ID linking the exact document ID and chunk sequence number. When retrieved chunks do not contain sufficient evidence, CiteVault abstains with INSUFFICIENT_EVIDENCE instead of fabricating an answer.
