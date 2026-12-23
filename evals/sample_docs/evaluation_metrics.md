# Retrieval Metrics
Recall@K measures whether the ground-truth source document appears inside the top-K retrieved chunks. Mean Reciprocal Rank (MRR) rewards placing the correct source at rank 1 rather than rank 4.

# Generation Faithfulness and Hallucination
Citation Precision verifies that every bracketed chunk ID in the generated answer actually exists in the retrieved context. Faithfulness checks sentence-level lexical grounding against cited chunks, and Hallucination Rate is defined as 1 minus Faithfulness.

# Latency Budgets
CiteVault tracks P50 and P95 end-to-end latency in milliseconds across the entire benchmark so regressions in indexing or reranking are caught immediately in CI.
