#!/usr/bin/env python3
"""Evaluation harness: retrieval quality and (optionally) answer correctness.

Usage:
    uv run python scripts/eval.py                    # retrieval only, synthetic doc
    uv run python scripts/eval.py --llm              # also generate answers via Ollama
    uv run python scripts/eval.py --pdf handbook.pdf --json results.json

Retrieval is measured without an LLM, so it runs anywhere. Answer correctness
needs a reachable Ollama server and is skipped otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import rag_engine as engine  # noqa: E402

# (question, expected page, keywords that must appear in the retrieved context)
GOLDEN: list[tuple[str, int, list[str]]] = [
    ("How many vacation days do I accrue each month?", 1, ["1.67"]),
    ("What is the deadline for submitting receipts?", 2, ["30 days", "thirty"]),
    ("How many days a week can I work remotely?", 3, ["3 days", "three days"]),
    ("What is the home office equipment budget?", 3, ["500"]),
    ("How long does reimbursement take?", 2, ["14 business days", "fourteen"]),
]


def build_sample_pdf(path: Path) -> None:
    """A three-page handbook with one unambiguous fact per page."""
    import pymupdf

    doc = pymupdf.open()
    pages = [
        (
            "Section 1: Paid Time Off\n\n"
            "Full-time employees accrue 1.67 vacation days per month, up to a "
            "maximum of 20 vacation days per calendar year. Vacation requests "
            "must be approved by a direct manager at least two weeks in advance."
        ),
        (
            "Section 2: Expense Reimbursement\n\n"
            "Receipts must be submitted within 30 days of purchase. Approved "
            "reimbursement is paid within 14 business days. Expenses over 500 "
            "US dollars require prior written approval from a department head."
        ),
        (
            "Section 3: Remote Work\n\n"
            "Employees may work remotely up to 3 days per week with manager "
            "approval. Each employee receives a home office equipment budget of "
            "500 US dollars per year. Fully remote arrangements require an "
            "exception approved by Human Resources."
        ),
    ]
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(72, 72, 523, 720), text, fontsize=11)
    doc.save(str(path))
    doc.close()


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answers.")
    parser.add_argument("--pdf", type=Path, help="PDF to evaluate (default: synthetic handbook)")
    parser.add_argument("--llm", action="store_true", help="generate answers with Ollama")
    parser.add_argument("--k", type=int, default=3, help="chunks retrieved per question")
    parser.add_argument("--json", type=Path, help="write raw results as JSON")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        engine.DB_DIR = os.path.join(tmp, "lancedb")
        engine.TABLE_NAME = "eval_table"

        pdf_path = args.pdf
        if pdf_path is None:
            pdf_path = Path(tmp) / "handbook.pdf"
            build_sample_pdf(pdf_path)
        source = pdf_path.name

        started = time.perf_counter()
        result = engine.ingest_pdf_bytes(pdf_path.read_bytes(), source)
        ingest_ms = (time.perf_counter() - started) * 1000
        print(f"Ingested {result.chunks} chunks from {result.pages} pages in {ingest_ms:.0f} ms\n")

        rows = []
        retrieve_ms: list[float] = []
        answer_ms: list[float] = []
        hits = 0
        page_hits = 0
        correct = 0

        for question, expected_page, keywords in GOLDEN:
            started = time.perf_counter()
            raw_hits, citations = engine.retrieve(question, top_k=args.k)
            elapsed = (time.perf_counter() - started) * 1000
            retrieve_ms.append(elapsed)

            context = " \n".join(hit.get("text", "") for hit in raw_hits).lower()
            found = any(keyword.lower() in context for keyword in keywords)
            page_found = any(cite.page == expected_page for cite in citations)
            hits += int(found)
            page_hits += int(page_found)

            answer = ""
            ok = None
            if args.llm:
                started = time.perf_counter()
                try:
                    answer = engine.query_rag(question, top_k=args.k).text
                    ok = any(keyword.lower() in answer.lower() for keyword in keywords)
                except engine.RagError as exc:
                    answer = f"<error: {exc.message}>"
                    ok = False
                answer_ms.append((time.perf_counter() - started) * 1000)
                correct += int(bool(ok))

            rows.append(
                {
                    "question": question,
                    "expected_page": expected_page,
                    "recall": found,
                    "page_in_topk": page_found,
                    "retrieve_ms": round(elapsed, 1),
                    "answer": answer,
                    "answer_correct": ok,
                    "citations": [
                        {"source": c.source, "page": c.page, "score": c.score} for c in citations
                    ],
                }
            )

            status = "PASS" if found and page_found else "MISS"
            print(f"[{status}] {question}")
            print(
                f"        page {expected_page} in top-{args.k}: {page_found} | "
                f"keyword found: {found} | {elapsed:.0f} ms"
            )
            if args.llm:
                print(f"        answer: {answer[:160].strip() or '<empty>'}")
            print()

        total = len(GOLDEN)
        summary = {
            "source": source,
            "chunks": result.chunks,
            "pages": result.pages,
            "ingest_ms": round(ingest_ms, 1),
            "top_k": args.k,
            "recall": round(hits / total, 3),
            "page_hit_rate": round(page_hits / total, 3),
            "retrieve_p50_ms": round(statistics.median(retrieve_ms), 1),
            "retrieve_p95_ms": round(p95(retrieve_ms), 1),
            "answer_accuracy": round(correct / total, 3) if args.llm else None,
            "answer_p50_ms": round(statistics.median(answer_ms), 1) if answer_ms else None,
            "rows": rows,
        }

        print("=" * 60)
        print(f"recall@{args.k}          : {summary['recall']}")
        print(f"page hit rate        : {summary['page_hit_rate']}")
        print(f"retrieval p50 / p95  : {summary['retrieve_p50_ms']} / {summary['retrieve_p95_ms']} ms")
        if args.llm:
            print(f"answer accuracy      : {summary['answer_accuracy']}")
            print(f"answer p50 latency   : {summary['answer_p50_ms']} ms")
        print("=" * 60)

        if args.json:
            args.json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"wrote {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
