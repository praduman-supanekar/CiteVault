"""Zero-dependency HTTP REST API & Live Interactive Dashboard for CiteVault."""

from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from typing import Tuple

from citevault.evaluator import evaluate_answer, run_eval_benchmark, summary_to_dict
from citevault.generator import generate_grounded_answer
from citevault.hybrid_index import HybridIndex

MAX_PAYLOAD_BYTES = 2 * 1024 * 1024  # 2 MB safety cap

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>CiteVault v1.0 — Hybrid RAG + Auto-Eval Engine</title>
<style>
  :root { --bg:#0b1120; --card:#111827; --border:#1f2937; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --text:#f3f4f6; --muted:#9ca3af; }
  body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); }
  .wrap { max-width:980px; margin:0 auto; padding:24px 16px; }
  h1 { margin:0 0 6px; font-size:1.75rem; }
  .sub { color:var(--muted); margin:0 0 20px; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  @media(max-width:740px){ .grid{ grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:16px; }
  textarea, input { width:100%; box-sizing:border-box; background:#030712; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:10px; font-family:inherit; margin:6px 0 10px; }
  button { background:var(--accent); color:#030712; border:none; border-radius:8px; padding:9px 14px; font-weight:700; cursor:pointer; margin-right:6px; }
  button.sec { background:#1f2937; color:var(--text); }
  pre { background:#030712; padding:12px; border-radius:8px; overflow:auto; font-size:0.84rem; white-space:pre-wrap; }
  .answerBox { background:#030712; border:1px solid var(--border); border-radius:8px; padding:12px; line-height:1.55; margin:10px 0; }
  .cite { display:inline-block; background:#0c4a6e; color:#7dd3fc; padding:1px 7px; border-radius:6px; font-size:0.78rem; font-family:monospace; }
  .metrics { display:flex; flex-wrap:wrap; gap:8px; margin-top:8px; }
  .pill { background:#1e293b; color:#e2e8f0; padding:4px 10px; border-radius:999px; font-size:0.78rem; }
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
      <button class="sec" onclick="loadSources()">Refresh Sources</button>
      <pre id="ingestOut">Ready.</pre>
    </div>
    <div class="card">
      <h3>2. Ask with Strict Citations</h3>
      <input id="q" placeholder="Ask a question..." value="How does CiteVault combine sparse and dense retrieval?"/>
      <button onclick="ask()">Query &amp; Evaluate</button>
      <button class="sec" onclick="runEval()">Run 15-Q Eval Benchmark</button>
      <div id="ansHtml" class="answerBox">Ask a question or click Run 15-Q Eval Benchmark.</div>
      <div id="metricBar" class="metrics"></div>
      <pre id="ansOut" style="display:none"></pre>
    </div>
  </div>
</div>
<script>
function highlightCitations(txt){
  return txt.replace(/</g,'&lt;').replace(/\[([a-zA-Z0-9_]+#c\d{3})\]/g,'<span class="cite">[$1]</span>');
}
async function loadSources(){
  const r = await fetch('/api/sources');
  ingestOut.textContent = JSON.stringify(await r.json(), null, 2);
}
async function ingest(){
  const r = await fetch('/api/ingest',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source:src.value,text:doc.value})});
  ingestOut.textContent = JSON.stringify(await r.json(), null, 2);
}
async function ask(){
  const r = await fetch('/api/query',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q.value,top_k:4})});
  const d = await r.json();
  if(d.error){ ansHtml.textContent = 'Error: ' + d.error; return; }
  ansHtml.innerHTML = highlightCitations(d.answer || '');
  metricBar.innerHTML = `
    <span class="pill">Citation Precision: ${(d.eval.citation_precision*100).toFixed(0)}%</span>
    <span class="pill">Faithfulness: ${(d.eval.faithfulness_score*100).toFixed(0)}%</span>
    <span class="pill">Hallucination: ${(d.eval.hallucination_rate*100).toFixed(0)}%</span>
    <span class="pill">Latency: ${d.latency_ms} ms</span>`;
  ansOut.style.display = 'block';
  ansOut.textContent = JSON.stringify(d.sources, null, 2);
}
async function runEval(){
  ansHtml.textContent = 'Running 15-question golden benchmark...';
  metricBar.innerHTML = '';
  const r = await fetch('/api/eval');
  const d = await r.json();
  ansHtml.textContent = `15-Q Benchmark Complete (${d.mode})`;
  ansOut.style.display = 'block';
  ansOut.textContent = JSON.stringify(d, null, 2);
}
loadSources();
</script>
</body>
</html>"""


def make_handler(index: HybridIndex, dataset_path: str):
    class CiteVaultHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self._send_json(200, {"ok": True})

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
            elif self.path == "/api/sources":
                self._send_json(200, {"sources": index.list_sources(), "total_chunks": index.count_chunks()})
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
            if length > MAX_PAYLOAD_BYTES:
                self._send_json(413, {"error": "Payload exceeds 2 MB limit"})
                return
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                self._send_json(400, {"error": "Invalid JSON"})
                return

            if self.path == "/api/ingest":
                text = str(body.get("text", ""))
                source = str(body.get("source", "untitled.md")).strip() or "untitled.md"
                if not text.strip():
                    self._send_json(400, {"error": "Document text cannot be empty"})
                    return
                added = index.ingest_text(text, source=source)
                self._send_json(200, {"source": source, "chunks_added": added, "total_chunks": index.count_chunks()})
            elif self.path == "/api/query":
                question = str(body.get("question", "")).strip()
                if not question:
                    self._send_json(400, {"error": "Question cannot be empty"})
                    return
                top_k = max(1, min(20, int(body.get("top_k", 4))))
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
            elif self.path == "/api/sources/delete":
                source = str(body.get("source", "")).strip()
                if not source:
                    self._send_json(400, {"error": "source is required"})
                    return
                removed = index.delete_source(source)
                self._send_json(200, {"deleted_source": source, "chunks_removed": removed, "total_chunks": index.count_chunks()})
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
