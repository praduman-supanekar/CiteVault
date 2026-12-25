"""Hybrid Search Engine: SQLite FTS5 BM25 + Dense Cosine Embeddings + RRF Reranker."""

from dataclasses import dataclass
import hashlib
import json
import math
import os
import re
import sqlite3
import urllib.request
from typing import Dict, List, Optional, Tuple

from citevault.chunker import Chunk, chunk_document

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was",
    "were", "will", "with", "what", "when", "where", "who", "why", "how",
    "does", "do", "can", "this", "these", "those", "or", "if", "not",
}


def tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[\w.\-]+", text.lower(), flags=re.UNICODE)
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def local_hashed_embedding(text: str, dim: int = 192) -> List[float]:
    """Deterministic zero-dependency dense vector using word + char-3gram feature hashing."""
    vec = [0.0] * dim
    tokens = tokenize(text)
    if not tokens:
        return vec

    for tok in tokens:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
        sign = 1.0 if (h & 1) == 0 else -1.0
        vec[h % dim] += sign * 2.0
        # Character trigrams capture morphological similarity (e.g. "cache"/"caching")
        padded = f"^{tok}$"
        for i in range(max(0, len(padded) - 2)):
            tri = padded[i : i + 3]
            th = int(hashlib.md5(tri.encode("utf-8")).hexdigest()[:8], 16)
            tsign = 1.0 if (th & 1) == 0 else -1.0
            vec[th % dim] += tsign * 0.5

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 1e-9:
        vec = [v / norm for v in vec]
    return vec


def embed_text(text: str, use_gemini_api: bool = False) -> List[float]:
    """Uses Gemini text-embedding-004 if explicitly enabled & key present; otherwise deterministic local vector."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if use_gemini_api and api_key:
        try:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"text-embedding-004:embedContent?key={api_key}"
            )
            payload = json.dumps(
                {"content": {"parts": [{"text": text[:2000]}]}}
            ).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                vals = data.get("embedding", {}).get("values")
                if isinstance(vals, list) and vals:
                    norm = math.sqrt(sum(v * v for v in vals)) or 1.0
                    return [v / norm for v in vals]
        except Exception:
            pass
    return local_hashed_embedding(text)


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


@dataclass
class SearchHit:
    chunk: Chunk
    bm25_score: float
    vector_score: float
    rrf_score: float
    final_score: float


class HybridIndex:
    """SQLite-backed Hybrid Index (BM25 + Dense Vector + RRF + Cross-Signal Reranker)."""

    def __init__(self, db_path: str = ":memory:", use_gemini_embeddings: bool = False):
        self.db_path = db_path
        self.use_gemini_embeddings = use_gemini_embeddings
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                source TEXT NOT NULL,
                heading TEXT NOT NULL,
                text TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                embedding TEXT NOT NULL
            )
            """
        )
        self.fts_enabled = False
        try:
            cur.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
                USING fts5(chunk_id UNINDEXED, heading, text)
                """
            )
            self.fts_enabled = True
        except sqlite3.OperationalError:
            self.fts_enabled = False
        self.conn.commit()

    def ingest_text(self, text: str, source: str, max_words: int = 120, overlap_words: int = 25) -> int:
        self.delete_source(source)
        chunks = chunk_document(text, source, max_words=max_words, overlap_words=overlap_words)
        cur = self.conn.cursor()
        for c in chunks:
            emb = embed_text(f"{c.heading}\n{c.text}", use_gemini_api=self.use_gemini_embeddings)
            cur.execute(
                """
                INSERT OR REPLACE INTO chunks
                (chunk_id, doc_id, source, heading, text, start_line, end_line, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (c.chunk_id, c.doc_id, c.source, c.heading, c.text, c.start_line, c.end_line, json.dumps(emb)),
            )
            if self.fts_enabled:
                cur.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (c.chunk_id,))
                cur.execute(
                    "INSERT INTO chunks_fts (chunk_id, heading, text) VALUES (?, ?, ?)",
                    (c.chunk_id, c.heading, c.text),
                )
        self.conn.commit()
        return len(chunks)

    def ingest_directory(self, dir_path: str) -> Dict[str, int]:
        stats: Dict[str, int] = {}
        for root, _, files in os.walk(dir_path):
            for fname in sorted(files):
                if fname.endswith((".md", ".txt", ".py", ".rs", ".json", ".kt")):
                    full = os.path.join(root, fname)
                    with open(full, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                    rel = os.path.relpath(full, dir_path)
                    stats[rel] = self.ingest_text(content, source=rel)
        return stats

    def count_chunks(self) -> int:
        cur = self.conn.cursor()
        return int(cur.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def list_sources(self) -> List[Dict[str, object]]:
        cur = self.conn.cursor()
        rows = cur.execute(
            "SELECT source, COUNT(*) as cnt FROM chunks GROUP BY source ORDER BY source ASC"
        ).fetchall()
        return [{"source": r[0], "chunks": int(r[1])} for r in rows]

    def delete_source(self, source: str) -> int:
        cur = self.conn.cursor()
        ids = [r[0] for r in cur.execute("SELECT chunk_id FROM chunks WHERE source = ?", (source,)).fetchall()]
        cur.execute("DELETE FROM chunks WHERE source = ?", (source,))
        if self.fts_enabled and ids:
            cur.executemany("DELETE FROM chunks_fts WHERE chunk_id = ?", [(cid,) for cid in ids])
        self.conn.commit()
        return len(ids)

    def _load_all_chunks(self) -> List[Tuple[Chunk, List[float]]]:
        cur = self.conn.cursor()
        rows = cur.execute(
            "SELECT chunk_id, doc_id, source, heading, text, start_line, end_line, embedding FROM chunks"
        ).fetchall()
        out = []
        for r in rows:
            c = Chunk(r[0], r[1], r[2], r[3], r[4], r[5], r[6])
            out.append((c, json.loads(r[7])))
        return out

    def _bm25_scores(self, query: str, all_chunks: List[Tuple[Chunk, List[float]]]) -> Dict[str, float]:
        q_tokens = tokenize(query)
        if not q_tokens or not all_chunks:
            return {}

        # Pure-Python Okapi BM25 (works identically whether or not SQLite FTS5 is compiled in)
        n_docs = len(all_chunks)
        doc_tokens = {c.chunk_id: tokenize(f"{c.heading} {c.heading} {c.text}") for c, _ in all_chunks}
        avg_dl = sum(len(toks) for toks in doc_tokens.values()) / max(1, n_docs)

        df: Dict[str, int] = {}
        for toks in doc_tokens.values():
            for t in set(toks):
                df[t] = df.get(t, 0) + 1

        k1, b = 1.5, 0.75
        scores: Dict[str, float] = {}
        for cid, toks in doc_tokens.items():
            dl = len(toks)
            tf_map: Dict[str, int] = {}
            for t in toks:
                tf_map[t] = tf_map.get(t, 0) + 1
            score = 0.0
            for qt in q_tokens:
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                n_qi = df.get(qt, 0)
                idf = math.log((n_docs - n_qi + 0.5) / (n_qi + 0.5) + 1.0)
                score += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / max(1.0, avg_dl))))
            if score > 0.0:
                scores[cid] = score
        return scores

    def search(self, query: str, top_k: int = 5, rrf_k: int = 60, mode: str = "hybrid") -> List[SearchHit]:
        if mode not in ("hybrid", "bm25", "dense"):
            raise ValueError(f"Unsupported search mode: {mode}")
        all_chunks = self._load_all_chunks()
        if not all_chunks:
            return []

        bm25_map = self._bm25_scores(query, all_chunks)
        q_emb = embed_text(query, use_gemini_api=self.use_gemini_embeddings)
        vec_map = {c.chunk_id: max(0.0, cosine_similarity(q_emb, emb)) for c, emb in all_chunks}

        bm25_ranked = sorted(bm25_map.keys(), key=lambda cid: bm25_map[cid], reverse=True)
        vec_ranked = sorted(vec_map.keys(), key=lambda cid: vec_map[cid], reverse=True)

        bm25_rank = {cid: idx + 1 for idx, cid in enumerate(bm25_ranked)}
        vec_rank = {cid: idx + 1 for idx, cid in enumerate(vec_ranked)}

        q_tokens = set(tokenize(query))
        q_lower = query.lower().strip()
        chunk_by_id = {c.chunk_id: c for c, _ in all_chunks}

        hits: List[SearchHit] = []
        for cid, chunk in chunk_by_id.items():
            r_bm25 = 1.0 / (rrf_k + bm25_rank[cid]) if cid in bm25_rank else 0.0
            r_vec = 1.0 / (rrf_k + vec_rank[cid]) if cid in vec_rank else 0.0
            rrf = r_bm25 + r_vec

            # Cross-signal reranker: query token coverage + exact phrase + heading match
            c_tokens = set(tokenize(f"{chunk.heading} {chunk.text}"))
            coverage = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            phrase_boost = 0.015 if (len(q_lower) >= 6 and q_lower in chunk.text.lower()) else 0.0
            heading_overlap = len(q_tokens & set(tokenize(chunk.heading))) / max(1, len(q_tokens))
            if mode == "bm25":
                final = bm25_map.get(cid, 0.0)
            elif mode == "dense":
                final = vec_map.get(cid, 0.0)
            else:
                final = rrf + (0.02 * coverage) + (0.01 * heading_overlap) + phrase_boost

            hits.append(
                SearchHit(
                    chunk=chunk,
                    bm25_score=round(bm25_map.get(cid, 0.0), 4),
                    vector_score=round(vec_map.get(cid, 0.0), 4),
                    rrf_score=round(rrf, 5),
                    final_score=round(final, 5),
                )
            )

        hits.sort(key=lambda h: h.final_score, reverse=True)
        return hits[:top_k]
