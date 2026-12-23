"""Zero-dependency HTTP REST API & Live Interactive Dashboard for CiteVault."""

from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from typing import Tuple

from citevault.evaluator import evaluate_answer, run_eval_benchmark, summary_to_dict
from citevault.generator import generate_grounded_answer
from citevault.hybrid_index import HybridIndex

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>CiteVault — Hybrid RAG + Auto-Eval Engine</title>
<style>
  :root { --bg:#0b1120; --card:#111827; --border:#1f2937; --accent:#38bdf8; --ok:#22c55e; --text:#f3f4f6; --muted:#9ca3af; }
  body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); }
  .wrap { max-width:960px; margin:0 auto; padding:24px 16px; }
  h1 { margin:0 0 6px; font-size:1.75rem; }
  .sub { color:var(--muted); margin:0 0 24px; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  @media(max-width:720px){ .grid{ grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:16px; }
  textarea, input { width:100%; box-sizing:border-box; background:#030712; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:10px; font-family:inherit; margin:6px 0 10px; }
  button { background:var(--accent); color:#030712; border:none; border-radius:8px; padding:10px 16px; font-weight:700; cursor:pointer; }
  button.sec { background:#1f2937; color:var(--text); }
  pre { background:#030712; padding:12px; border-radius:8px; overflow:auto; font-size:0.85rem; white-space:pre-wrap; }
  .pill { display:inline-block; background:#0c4a6e; color:#bae6fd; padding:3px 10px; border-radius:999px; font-size:0.8rem; margin-right:6px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>CiteVault v1.0 — Hybrid RAG + Auto-Eval Engine</h1>
  <p class="sub">BM25 + Dense Vector + RRF Reranker + Strict Inline Citations + Live Faithfulness &amp; Hallucination Evals</p>
  <div class="grid">
    <div class="card">
      <h3>1. Ingest Document</h3>
      <input id="src" placeholder="Filename (e.g. architecture.md)" value="notes.md"/>
      <textarea id="doc" rows="6" placeholder="Paste Markdown, docs, or code..."></textarea>
      <button onclick="ingest()">Index Chunks</button>
      <pre id="ingestOut">Ready.</pre>
    </div>
    <div class="card">
      <h3>2. Ask with Strict Citations</h3>
      <input id="q" placeholder="Ask a question..." value="How does CiteVault rank search results?"/>
      <button onclick="ask()">Query &amp; Evaluate</button>
      <button class="sec" onclick="runEval()">Run 15-Q Eval Benchmark</button>
      <pre id="ansOut">Ask a question or click Run 15-Q Eval Benchmark.</pre>
    </div>
  </div>
</div>
<script>
async function ingest(){
  const r = await fetch('/api/ingest',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source:src.value,text:doc.value})});
  ingestOut.textContent = JSON.stringify(await r.json(), null, 2);
}
async function ask(){
  const r = await fetch('/api/query',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q.value,top_k:4})});
  ansOut.textContent = JSON.stringify(await r.json(), null, 2);
}
async function runEval(){
  ansOut.textContent = 'Running 15-question golden benchmark...';
  const r = await fetch('/api/eval');
  ansOut.textContent = JSON.stringify(await r.json(), null, 2);
}
</script>
</body>
</html>"""


def make_handler(index: HybridIndex, dataset_path: str):
    class CiteVaultHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/index.html":
                raw = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == "/api/health":
                self._send_json(200, {"status": "ok", "indexed_chunks": index.count_chunks()})
            elif self.path == "/api/eval":
                if not os.path.exists(dataset_path):
                    self._send_json(404, {"error": f"Dataset not found: {dataset_path}"})
                    return
                rep = run_eval_benchmark(index, dataset_path, top_k=4, provider="offline")
                self._send_json(200, summary_to_dict(rep))
            else:
                self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                self._send_json(400, {"error": "Invalid JSON"})
                return

            if self.path == "/api/ingest":
                text = str(body.get("text", ""))
                source = str(body.get("source", "untitled.md"))
                added = index.ingest_text(text, source=source)
                self._send_json(200, {"source": source, "chunks_added": added, "total_chunks": index.count_chunks()})
            elif self.path == "/api/query":
                question = str(body.get("question", "")).strip()
                top_k = int(body.get("top_k", 4))
                hits = index.search(question, top_k=top_k)
                gen = generate_grounded_answer(question, hits)
                ev = evaluate_answer(gen, hits)
                self._send_json(
                    200,
                    {
                        "question": question,
                        "answer": gen.answer,
                        "abstained": gen.abstained,
                        "provider": gen.provider_used,
                        "latency_ms": gen.latency_ms,
                        "eval": asdict(ev),
                        "sources": [
                            {
                                "chunk_id": h.chunk.chunk_id,
                                "source": h.chunk.source,
                                "heading": h.chunk.heading,
                                "final_score": h.final_score,
                            }
                            for h in hits
                        ],
                    },
                )
            else:
                self._send_json(404, {"error": "Not found"})

        def log_message(self, format: str, *args) -> None:
            return

    return CiteVaultHandler


def create_server(
    index: HybridIndex,
    dataset_path: str,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> Tuple[HTTPServer, str]:
    srv = HTTPServer((host, port), make_handler(index, dataset_path))
    actual_port = srv.server_address[1]
    return srv, f"http://{host}:{actual_port}"
