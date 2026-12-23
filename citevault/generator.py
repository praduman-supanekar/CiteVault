"""Strict Inline-Citation RAG Generator (Gemini / Groq / Ollama / Grounded Offline Fallback)."""

from dataclasses import dataclass
import json
import os
import re
import time
import urllib.request
from typing import List, Optional

from citevault.hybrid_index import SearchHit, tokenize

REFUSAL_TOKEN = "INSUFFICIENT_EVIDENCE"


@dataclass
class GenerationResult:
    answer: str
    cited_chunk_ids: List[str]
    provider_used: str
    latency_ms: float
    abstained: bool


def extract_citations(answer: str) -> List[str]:
    return re.findall(r"\[([a-zA-Z0-9_]+#c\d{3})\]", answer)


def _offline_extractive_answer(query: str, hits: List[SearchHit], min_overlap: float = 0.25) -> GenerationResult:
    t0 = time.perf_counter()
    q_tokens = set(tokenize(query))
    if not hits or not q_tokens:
        return GenerationResult(
            answer=f"{REFUSAL_TOKEN}: No relevant context was found in the indexed documents.",
            cited_chunk_ids=[],
            provider_used="offline-extractive",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            abstained=True,
        )

    scored_sents = []
    for hit in hits:
        sents = re.split(r"(?<=[.!?])\s+|\n+", hit.chunk.text.strip())
        for sent in sents:
            sent = sent.strip()
            if len(sent) < 12:
                continue
            s_tokens = set(tokenize(f"{hit.chunk.heading} {sent}"))
            overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
            if overlap >= min_overlap:
                scored_sents.append((overlap + hit.final_score, sent, hit.chunk.chunk_id))

    if not scored_sents:
        return GenerationResult(
            answer=f"{REFUSAL_TOKEN}: The indexed documents do not contain verified facts to answer this question.",
            cited_chunk_ids=[],
            provider_used="offline-extractive",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            abstained=True,
        )

    scored_sents.sort(key=lambda x: x[0], reverse=True)
    selected = []
    seen = set()
    for _, sent, cid in scored_sents:
        norm = sent.lower()
        if norm in seen:
            continue
        seen.add(norm)
        selected.append(f"{sent.rstrip('.')} [{cid}].")
        if len(selected) >= 3:
            break

    answer = " ".join(selected)
    return GenerationResult(
        answer=answer,
        cited_chunk_ids=extract_citations(answer),
        provider_used="offline-extractive",
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        abstained=False,
    )


def _call_llm(provider: str, api_key: str, model: str, prompt: str) -> str:
    prov = provider.lower().strip()
    if prov == "gemini":
        mdl = model or "gemini-2.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
        body = json.dumps(
            {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.1}}
        ).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["candidates"][0]["content"]["parts"][0]["text"]

    if prov == "ollama":
        mdl = model or "llama3.2"
        body = json.dumps({"model": mdl, "prompt": prompt, "stream": False}).encode("utf-8")
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8")).get("response", "")

    base = "https://api.groq.com/openai/v1/chat/completions" if prov == "groq" else "https://api.openai.com/v1/chat/completions"
    mdl = model or ("openai/gpt-oss-120b" if prov == "groq" else "gpt-4o-mini")
    body = json.dumps(
        {"model": mdl, "temperature": 0.1, "messages": [{"role": "user", "content": prompt}]}
    ).encode("utf-8")
    req = urllib.request.Request(
        base,
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


def generate_grounded_answer(
    query: str,
    hits: List[SearchHit],
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> GenerationResult:
    """Generates a strictly cited answer; falls back cleanly to offline extractive mode if no API key."""
    prov = (provider or os.environ.get("CITEVAULT_PROVIDER", "offline")).lower().strip()
    key = api_key if api_key is not None else os.environ.get("CITEVAULT_API_KEY", "").strip()
    mdl = model or os.environ.get("CITEVAULT_MODEL", "").strip()

    if prov == "offline" or (prov != "ollama" and not key):
        return _offline_extractive_answer(query, hits)

    context_blocks = "\n\n".join(
        f"[{h.chunk.chunk_id}] (source: {h.chunk.source}, heading: {h.chunk.heading})\n{h.chunk.text}"
        for h in hits
    )
    prompt = (
        "You are CiteVault, a strict zero-hallucination RAG assistant.\n"
        "RULES:\n"
        "1. Answer ONLY using facts explicitly present in CONTEXT.\n"
        "2. Append the exact bracketed chunk ID (e.g. [doc_123456#c001]) after EVERY claim.\n"
        f"3. If CONTEXT does not contain the answer, reply ONLY with: {REFUSAL_TOKEN}\n\n"
        f"CONTEXT:\n{context_blocks}\n\nQUESTION: {query}\nANSWER:"
    )

    t0 = time.perf_counter()
    try:
        raw = _call_llm(prov, key, mdl, prompt).strip()
        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        abstained = REFUSAL_TOKEN in raw
        return GenerationResult(
            answer=raw,
            cited_chunk_ids=extract_citations(raw),
            provider_used=f"{prov}:{mdl or 'default'}",
            latency_ms=latency,
            abstained=abstained,
        )
    except Exception:
        return _offline_extractive_answer(query, hits)
