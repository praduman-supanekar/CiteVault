"""Automated RAG Evaluation Suite: Recall@K, MRR, Citation Precision, Faithfulness, Hallucination & P95 Latency."""

from dataclasses import asdict, dataclass
import json
import re
import time
from typing import Dict, List

from citevault.generator import GenerationResult, extract_citations, generate_grounded_answer
from citevault.hybrid_index import HybridIndex, SearchHit, tokenize


@dataclass
class AnswerEval:
    citation_precision: float
    faithfulness_score: float
    hallucination_rate: float
    valid_citations: int
    total_citations: int


@dataclass
class BenchmarkSummary:
    total_questions: int
    answerable_questions: int
    unanswerable_questions: int
    recall_at_k: float
    mrr: float
    avg_citation_precision: float
    avg_faithfulness: float
    avg_hallucination_rate: float
    unanswerable_refusal_accuracy: float
    p50_latency_ms: float
    p95_latency_ms: float
    mode: str


def evaluate_answer(gen: GenerationResult, hits: List[SearchHit]) -> AnswerEval:
    """Computes citation precision, faithfulness, and hallucination rate against retrieved chunks."""
    if gen.abstained:
        return AnswerEval(
            citation_precision=1.0,
            faithfulness_score=1.0,
            hallucination_rate=0.0,
            valid_citations=0,
            total_citations=0,
        )

    hit_map = {h.chunk.chunk_id: h.chunk for h in hits}
    cited = extract_citations(gen.answer)
    valid = [c for c in cited if c in hit_map]
    citation_precision = (len(valid) / len(cited)) if cited else 0.0

    # Sentence-level faithfulness against cited (or top-k) chunks
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", gen.answer) if len(s.strip()) >= 10]
    if not sentences:
        return AnswerEval(citation_precision, 0.0, 1.0, len(valid), len(cited))

    supported = 0
    for sent in sentences:
        s_cids = [c for c in extract_citations(sent) if c in hit_map]
        clean_sent = re.sub(r"\[[a-zA-Z0-9_]+#c\d{3}\]", "", sent)
        s_tokens = set(tokenize(clean_sent))
        if not s_tokens:
            supported += 1
            continue
        target_chunks = [hit_map[c] for c in s_cids] if s_cids else [h.chunk for h in hits]
        ctx_tokens = set()
        for ch in target_chunks:
            ctx_tokens.update(tokenize(f"{ch.heading} {ch.text}"))
        overlap = len(s_tokens & ctx_tokens) / max(1, len(s_tokens))
        if overlap >= 0.45 and (len(s_cids) > 0):
            supported += 1

    faithfulness = supported / len(sentences)
    hallucination = 1.0 - faithfulness
    return AnswerEval(
        citation_precision=round(citation_precision, 4),
        faithfulness_score=round(faithfulness, 4),
        hallucination_rate=round(hallucination, 4),
        valid_citations=len(valid),
        total_citations=len(cited),
    )


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def run_eval_benchmark(
    index: HybridIndex,
    dataset_path: str,
    top_k: int = 4,
    provider: str = "offline",
    retrieval_mode: str = "hybrid",
) -> BenchmarkSummary:
    with open(dataset_path, "r", encoding="utf-8") as f:
        items = json.load(f)

    recalls, mrrs, cite_precs, faiths, hallus, latencies = [], [], [], [], [], []
    unans_total = 0
    unans_correct = 0
    ans_total = 0

    for item in items:
        q = item["question"]
        expected_source = item.get("expected_source")
        answerable = bool(item.get("answerable", True))

        t0 = time.perf_counter()
        hits = index.search(q, top_k=top_k, mode=retrieval_mode)
        gen = generate_grounded_answer(q, hits, provider=provider)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        if not answerable:
            unans_total += 1
            if gen.abstained:
                unans_correct += 1
            continue

        ans_total += 1
        # Retrieval Recall@K & MRR
        hit_sources = [h.chunk.source for h in hits]
        if expected_source and expected_source in hit_sources:
            recalls.append(1.0)
            rank = hit_sources.index(expected_source) + 1
            mrrs.append(1.0 / rank)
        else:
            recalls.append(0.0)
            mrrs.append(0.0)

        ev = evaluate_answer(gen, hits)
        cite_precs.append(ev.citation_precision)
        faiths.append(ev.faithfulness_score)
        hallus.append(ev.hallucination_rate)

    def _avg(xs: List[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    return BenchmarkSummary(
        total_questions=len(items),
        answerable_questions=ans_total,
        unanswerable_questions=unans_total,
        recall_at_k=_avg(recalls),
        mrr=_avg(mrrs),
        avg_citation_precision=_avg(cite_precs),
        avg_faithfulness=_avg(faiths),
        avg_hallucination_rate=_avg(hallus),
        unanswerable_refusal_accuracy=round(unans_correct / max(1, unans_total), 4),
        p50_latency_ms=_percentile(latencies, 50),
        p95_latency_ms=_percentile(latencies, 95),
        mode=f"{provider}:{retrieval_mode}",
    )


def summary_to_dict(summary: BenchmarkSummary) -> Dict:
    return asdict(summary)


def format_markdown_report(summary: BenchmarkSummary) -> str:
    """Formats a BenchmarkSummary as a clean GitHub-flavored Markdown scorecard."""
    return "\n".join([
        "## CiteVault RAG Evaluation Scorecard",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Mode | `{summary.mode}` |",
        f"| Questions (Answerable / Unanswerable) | {summary.total_questions} ({summary.answerable_questions} / {summary.unanswerable_questions}) |",
        f"| Recall@K | {summary.recall_at_k * 100:.1f}% |",
        f"| MRR (Mean Reciprocal Rank) | {summary.mrr:.4f} |",
        f"| Citation Precision | {summary.avg_citation_precision * 100:.1f}% |",
        f"| Faithfulness Score | {summary.avg_faithfulness * 100:.1f}% |",
        f"| Hallucination Rate | {summary.avg_hallucination_rate * 100:.1f}% |",
        f"| Unanswerable Refusal Accuracy | {summary.unanswerable_refusal_accuracy * 100:.1f}% |",
        f"| P50 / P95 Latency | {summary.p50_latency_ms} ms / {summary.p95_latency_ms} ms |",
    ])


def run_ablation_benchmark(
    index: HybridIndex,
    dataset_path: str,
    top_k: int = 4,
    provider: str = "offline",
) -> Dict[str, BenchmarkSummary]:
    """Compares BM25-only, Dense-only, and Hybrid RRF retrieval on the same dataset."""
    return {
        m: run_eval_benchmark(index, dataset_path, top_k=top_k, provider=provider, retrieval_mode=m)
        for m in ("bm25", "dense", "hybrid")
    }


def format_ablation_markdown(results: Dict[str, BenchmarkSummary]) -> str:
    """Formats BM25 vs Dense vs Hybrid ablation results as a Markdown comparison table."""
    lines = [
        "## CiteVault Retrieval Ablation (BM25 vs Dense vs Hybrid)",
        "",
        "| Retrieval Mode | Recall@K | MRR | Citation Precision | Refusal Accuracy | P95 Latency |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, r in results.items():
        lines.append(
            f"| `{mode}` | {r.recall_at_k * 100:.1f}% | {r.mrr:.4f} | "
            f"{r.avg_citation_precision * 100:.1f}% | {r.unanswerable_refusal_accuracy * 100:.1f}% | {r.p95_latency_ms} ms |"
        )
    return "\n".join(lines)
