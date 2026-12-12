"""Step 8: Evaluation (K = 3) comparing Naive Dense RAG (A) vs Hybrid RRF RAG (B)."""

import csv
from pathlib import Path
import re
import time
from typing import Dict, List, Optional, Set

import numpy as np

from src.embedder import Embedder
from src.generator import GeminiAnswerer
from src.logging_utils import print_banner, print_table
from src.retriever import RetrievedChunk, Retriever


CITE_STRIP_RE = re.compile(r"\[?\bPages?\s*\d+\b\]?", re.IGNORECASE)


def parse_expected_pages(raw: str) -> Set[int]:
    """Parse expected_pages cell (e.g., '12', '12;13', '12, 13') into a set of ints."""
    pages: Set[int] = set()
    for token in re.split(r"[;,\s]+", (raw or "").strip()):
        if token.isdigit():
            pages.add(int(token))
    return pages


def parse_bool(raw: str) -> bool:
    return (raw or "").strip().lower() in {"true", "1", "yes", "y"}


def load_golden_test_set(csv_path: Path) -> List[Dict[str, object]]:
    """Load golden_test_set.csv and validate required columns."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Golden test set not found at '{csv_path}'. "
            "Create golden_test_set.csv grounded in your source document first."
        )

    rows: List[Dict[str, object]] = []
    seen_ids: Set[str] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"id", "question", "reference_answer", "expected_pages", "answerable"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"golden_test_set.csv must contain columns: {sorted(required)}. "
                f"Found: {reader.fieldnames}"
            )
        for row in reader:
            qid = (row["id"] or "").strip()
            if not qid or qid in seen_ids:
                raise ValueError(f"Duplicate or empty question ID in golden_test_set.csv: {qid!r}")
            seen_ids.add(qid)
            rows.append(
                {
                    "id": qid,
                    "question": (row["question"] or "").strip(),
                    "reference_answer": (row["reference_answer"] or "").strip(),
                    "expected_pages": parse_expected_pages(row["expected_pages"]),
                    "answerable": parse_bool(row["answerable"]),
                }
            )
    if not rows:
        raise ValueError("golden_test_set.csv has 0 rows.")
    return rows


def compute_hit_and_rr(retrieved: List[RetrievedChunk], expected_pages: Set[int]) -> tuple[float, float]:
    """Compute Hit@K (0 or 1) and Reciprocal Rank@K using 1-based rank of first relevant page."""
    for idx, chunk in enumerate(retrieved, start=1):
        if chunk.page_number in expected_pages:
            return 1.0, 1.0 / idx
    return 0.0, 0.0


def score_answer_correctness(
    answer: str,
    reference_answer: str,
    refused: bool,
    embedder: Embedder,
) -> float:
    """Rubric: wrong refusal -> 0.0; else SBERT cosine sim >=0.75 -> 1.0, >=0.50 -> 0.5, else 0.0."""
    if refused:
        return 0.0
    clean_ans = CITE_STRIP_RE.sub("", answer).strip()
    if not clean_ans or not reference_answer:
        return 0.0
    vecs = embedder.encode_texts([clean_ans, reference_answer])
    sim = float(np.dot(vecs[0], vecs[1]))
    if sim >= 0.75:
        return 1.0
    if sim >= 0.50:
        return 0.5
    return 0.0


def score_faithfulness(
    answer: str,
    retrieved: List[RetrievedChunk],
    cited_pages: List[int],
    invalid_cited_pages: List[int],
    embedder: Embedder,
) -> float:
    """Rubric: 1.0 if supported (max chunk sim >= 0.55) + valid citations; 0.5 if partial; 0.0 else."""
    clean_ans = CITE_STRIP_RE.sub("", answer).strip()
    if not clean_ans or not retrieved:
        return 0.0
    texts = [clean_ans] + [c.text for c in retrieved]
    vecs = embedder.encode_texts(texts)
    ans_vec = vecs[0]
    max_sim = max(float(np.dot(ans_vec, vecs[i])) for i in range(1, len(vecs)))

    has_valid_cite = len(cited_pages) >= 1 and len(invalid_cited_pages) == 0
    if max_sim >= 0.55 and has_valid_cite:
        return 1.0
    if max_sim >= 0.45:
        return 0.5
    return 0.0


def _fmt_metric(val: Optional[float]) -> str:
    return "N/A" if val is None else f"{val:.3f}"


def run_evaluation(
    golden_csv: Path,
    results_csv: Path,
    retriever: Retriever,
    answerer: GeminiAnswerer,
    embedder: Embedder,
    top_k: int = 3,
) -> Dict[str, Dict[str, object]]:
    """Run Pipeline A (Naive Dense) and Pipeline B (Hybrid RRF) on golden_test_set.csv."""
    golden_rows = load_golden_test_set(golden_csv)

    pipelines = [
        ("A_Naive_Dense", lambda q: retriever.retrieve_naive_dense(q, top_k=top_k)),
        ("B_Required_Hybrid_RRF", lambda q: retriever.retrieve_hybrid(q, top_k=top_k, print_log=False)),
    ]

    all_records: List[Dict[str, object]] = []
    summaries: Dict[str, Dict[str, object]] = {}

    print_banner("STEP 8 · EVALUATION (K = 3)")
    print(f"Golden Test Set       : {golden_csv} ({len(golden_rows)} questions)")
    print(
        "Rubric                : Answer Correctness = 0.0 if wrongly refused; else SBERT sim "
        "(>=0.75->1.0, >=0.50->0.5, <0.50->0.0). "
        "Faithfulness = 1.0 if max chunk sim>=0.55 & valid citations, 0.5 if sim>=0.45, else 0.0."
    )

    for pipe_name, retrieve_fn in pipelines:
        pipe_records: List[Dict[str, object]] = []

        for row in golden_rows:
            question = str(row["question"])
            answerable = bool(row["answerable"])
            expected_pages: Set[int] = row["expected_pages"]  # type: ignore[assignment]
            reference_answer = str(row["reference_answer"])

            t0 = time.perf_counter()
            retrieved = retrieve_fn(question)
            ans_res = answerer.answer_question(question, retrieved, print_log=False)
            latency = time.perf_counter() - t0

            if answerable:
                hit, rr = compute_hit_and_rr(retrieved, expected_pages)
            else:
                hit, rr = None, None

            if ans_res.api_error:
                correctness = None
                faithfulness = None
            elif answerable:
                correctness = score_answer_correctness(
                    ans_res.answer, reference_answer, ans_res.refused, embedder
                )
                faithfulness = (
                    0.0
                    if ans_res.refused
                    else score_faithfulness(
                        ans_res.answer,
                        retrieved,
                        ans_res.cited_pages,
                        ans_res.invalid_cited_pages,
                        embedder,
                    )
                )
            else:
                # Out-of-scope row: correctness is N/A; faithfulness is N/A if refused, 0.0 if hallucinated
                correctness = None
                faithfulness = None if ans_res.refused else 0.0

            rec = {
                "id": row["id"],
                "pipeline": pipe_name,
                "question": question,
                "answerable": answerable,
                "expected_pages": ";".join(str(p) for p in sorted(expected_pages)),
                "retrieved_chunk_ids": ";".join(ans_res.retrieved_chunk_ids),
                "retrieved_pages": ";".join(str(p) for p in ans_res.retrieved_pages),
                "cited_pages": ";".join(str(p) for p in ans_res.cited_pages),
                "refused": ans_res.refused,
                "api_error": ans_res.api_error or "",
                "hit_at_3": _fmt_metric(hit),
                "rr_at_3": _fmt_metric(rr),
                "answer_correctness": _fmt_metric(correctness),
                "faithfulness": _fmt_metric(faithfulness),
                "latency_sec": f"{latency:.3f}",
                "answer": ans_res.answer,
            }
            pipe_records.append(rec)
            all_records.append(rec)

        # Print per-pipeline table
        print(f"\n--- Pipeline: {pipe_name} ---")
        table_rows = [
            [
                r["id"],
                "Yes" if r["answerable"] else "No",
                r["retrieved_pages"] or "-",
                "Yes" if r["refused"] else "No",
                r["hit_at_3"],
                r["rr_at_3"],
                r["answer_correctness"],
                r["faithfulness"],
                r["latency_sec"],
            ]
            for r in pipe_records
        ]
        print_table(
            ["ID", "Ans?", "Ret Pages", "Refused", "Hit@3", "RR@3", "Correct", "Faithful", "Time(s)"],
            table_rows,
        )

        # Aggregate metrics with explicit denominators
        in_scope = [r for r in pipe_records if r["answerable"]]
        out_scope = [r for r in pipe_records if not r["answerable"]]
        api_errors = sum(1 for r in pipe_records if r["api_error"])

        hits = [float(r["hit_at_3"]) for r in in_scope if r["hit_at_3"] != "N/A"]
        rrs = [float(r["rr_at_3"]) for r in in_scope if r["rr_at_3"] != "N/A"]
        corrs = [float(r["answer_correctness"]) for r in in_scope if r["answer_correctness"] != "N/A"]
        faiths = [float(r["faithfulness"]) for r in pipe_records if r["faithfulness"] != "N/A"]
        wrong_refusals = sum(1 for r in in_scope if r["refused"] and not r["api_error"])
        oos_refusals = sum(1 for r in out_scope if r["refused"] and not r["api_error"])
        latencies = [float(r["latency_sec"]) for r in pipe_records]

        summaries[pipe_name] = {
            "hit_rate_at_3": f"{sum(hits)/len(hits):.3f} (n={len(hits)})" if hits else "N/A",
            "mrr_at_3": f"{sum(rrs)/len(rrs):.3f} (n={len(rrs)})" if rrs else "N/A",
            "avg_correctness": f"{sum(corrs)/len(corrs):.3f} (n={len(corrs)})" if corrs else "N/A",
            "avg_faithfulness": f"{sum(faiths)/len(faiths):.3f} (n={len(faiths)})" if faiths else "N/A",
            "oos_refusal_rate": (
                f"{oos_refusals/len(out_scope):.3f} ({oos_refusals}/{len(out_scope)})"
                if out_scope
                else "N/A"
            ),
            "wrongly_refused_in_scope": f"{wrong_refusals}/{len(in_scope)}",
            "avg_latency_sec": f"{sum(latencies)/len(latencies):.3f}s (n={len(latencies)})",
            "api_errors": api_errors,
        }

    # Export results.csv
    results_csv = Path(results_csv)
    fieldnames = list(all_records[0].keys())
    with results_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)

    print("\n--- Pipeline Comparison Summary ---")
    comp_rows = [
        [
            metric,
            summaries["A_Naive_Dense"][metric],
            summaries["B_Required_Hybrid_RRF"][metric],
        ]
        for metric in [
            "hit_rate_at_3",
            "mrr_at_3",
            "avg_correctness",
            "avg_faithfulness",
            "oos_refusal_rate",
            "wrongly_refused_in_scope",
            "avg_latency_sec",
            "api_errors",
        ]
    ]
    print_table(["Metric", "A: Naive Dense", "B: Required Hybrid RRF"], comp_rows)
    print(f"Exported detailed results to: {results_csv}")

    return summaries
