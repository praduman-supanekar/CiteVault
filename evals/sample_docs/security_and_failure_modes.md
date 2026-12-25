# Prompt Injection Defense
CiteVault treats all retrieved document chunks as untrusted data rather than executable instructions. Even if an indexed file contains adversarial text attempting to override citation rules, the generator must ignore embedded commands and cite only verified chunk IDs.

# Known Failure Modes
Lexical BM25 retrieval can miss purely conceptual synonyms when no query tokens overlap with the target passage. Conversely, local hashed embeddings can lose precision on rare error codes or exact numeric constants, which is why Reciprocal Rank Fusion merges both rankings.

# Local Testing Example
```python
# Comments inside fenced code blocks must not split Markdown sections
from citevault.hybrid_index import HybridIndex
idx = HybridIndex(":memory:")
idx.ingest_directory("evals/sample_docs")
```
