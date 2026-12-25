"""Structure-aware document chunker with deterministic IDs and line tracking."""

from dataclasses import dataclass
import hashlib
import re
from typing import List


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    heading: str
    text: str
    start_line: int
    end_line: int


def _make_doc_id(source: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", source.lower()).strip("_")[:24] or "doc"
    short_hash = hashlib.sha1(source.encode("utf-8")).hexdigest()[:6]
    return f"{slug}_{short_hash}"


def chunk_document(
    text: str,
    source: str,
    max_words: int = 120,
    overlap_words: int = 25,
) -> List[Chunk]:
    """Splits text into overlapping structure-aware chunks preserving headings and fenced code blocks."""
    if not text or not text.strip():
        return []

    doc_id = _make_doc_id(source)
    lines = text.splitlines()
    sections = []
    current_heading = "Introduction"
    buf_lines = []
    buf_start = 1
    in_code_fence = False

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code_fence = not in_code_fence
            if not buf_lines:
                buf_start = idx
            buf_lines.append(line)
            continue

        if not in_code_fence and re.match(r"^#{1,6}\s+", stripped):
            if buf_lines:
                sections.append((current_heading, buf_start, idx - 1, "\n".join(buf_lines).strip()))
                buf_lines = []
            current_heading = stripped.lstrip("#").strip() or current_heading
            buf_start = idx
        else:
            if not buf_lines:
                buf_start = idx
            buf_lines.append(line)

    if buf_lines:
        sections.append((current_heading, buf_start, len(lines), "\n".join(buf_lines).strip()))

    chunks: List[Chunk] = []
    seq = 1
    step = max(1, max_words - overlap_words)

    for heading, s_line, e_line, body in sections:
        if not body:
            continue
        words = body.split()
        if len(words) <= max_words:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}#c{seq:03d}",
                    doc_id=doc_id,
                    source=source,
                    heading=heading,
                    text=body,
                    start_line=s_line,
                    end_line=e_line,
                )
            )
            seq += 1
        else:
            for i in range(0, len(words), step):
                window = words[i : i + max_words]
                if not window:
                    break
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}#c{seq:03d}",
                        doc_id=doc_id,
                        source=source,
                        heading=heading,
                        text=" ".join(window),
                        start_line=s_line,
                        end_line=e_line,
                    )
                )
                seq += 1
                if i + max_words >= len(words):
                    break

    return chunks
