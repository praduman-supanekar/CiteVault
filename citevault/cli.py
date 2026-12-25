"""Command-line interface for CiteVault Hybrid RAG + Auto-Eval Engine."""

import argparse
from dataclasses import asdict
import json
import os

from citevault.evaluator import evaluate_answer, format_ablation_markdown, format_markdown_report, run_ablation_benchmark, run_eval_benchmark, summary_to_dict
from citevault.generator import generate_grounded_answer
from citevault.hybrid_index import HybridIndex
from citevault.server import create_server


def main() -> None:
    parser = argparse.ArgumentParser(prog="citevault", description="CiteVault Hybrid RAG + Auto-Eval Engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest a directory of docs into SQLite index")
    p_ing.add_argument("--docs", default="evals/sample_docs")
    p_ing.add_argument("--db", default="citevault.db")

    p_q = sub.add_parser("query", help="Ask a grounded question with inline citations & evals")
    p_q.add_argument("question")
    p_q.add_argument("--db", default="citevault.db")
    p_q.add_argument("--top-k", type=int, default=4)

    p_ev = sub.add_parser("eval", help="Run the Golden RAG Eval Benchmark")
    p_ev.add_argument("--docs", default="evals/sample_docs")
    p_ev.add_argument("--dataset", default="evals/golden_dataset.json")
    p_ev.add_argument("--top-k", type=int, default=4)
    p_ev.add_argument("--provider", default="offline")
    p_ev.add_argument("--markdown", action="store_true", help="Print Markdown scorecard table")
    p_ev.add_argument("--ablation", action="store_true", help="Compare bm25 vs dense vs hybrid retrieval")

    p_srv = sub.add_parser("serve", help="Start live Web UI + REST API server")
    p_srv.add_argument("--docs", default="evals/sample_docs")
    p_srv.add_argument("--dataset", default="evals/golden_dataset.json")
    p_srv.add_argument("--db", default=":memory:")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)

    args = parser.parse_args()

    if args.cmd == "ingest":
        idx = HybridIndex(args.db)
        stats = idx.ingest_directory(args.docs)
        print(json.dumps({"ingested": stats, "total_chunks": idx.count_chunks()}, indent=2))
    elif args.cmd == "query":
        idx = HybridIndex(args.db)
        hits = idx.search(args.question, top_k=args.top_k)
        gen = generate_grounded_answer(args.question, hits)
        ev = evaluate_answer(gen, hits)
        print(json.dumps({"answer": gen.answer, "abstained": gen.abstained, "eval": asdict(ev)}, indent=2))
    elif args.cmd == "eval":
        idx = HybridIndex(":memory:")
        idx.ingest_directory(args.docs)
        if args.ablation:
            res = run_ablation_benchmark(idx, args.dataset, top_k=args.top_k, provider=args.provider)
            if args.markdown:
                print(format_ablation_markdown(res))
            else:
                print(json.dumps({k: summary_to_dict(v) for k, v in res.items()}, indent=2))
        else:
            rep = run_eval_benchmark(idx, args.dataset, top_k=args.top_k, provider=args.provider)
            if args.markdown:
                print(format_markdown_report(rep))
            else:
                print(json.dumps(summary_to_dict(rep), indent=2))
    elif args.cmd == "serve":
        idx = HybridIndex(args.db)
        if os.path.isdir(args.docs):
            idx.ingest_directory(args.docs)
        srv, url = create_server(idx, args.dataset, host=args.host, port=args.port)
        print(f"CiteVault live dashboard running at {url} ({idx.count_chunks()} chunks indexed)")
        srv.serve_forever()


if __name__ == "__main__":
    main()
