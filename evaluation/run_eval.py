"""Runs real retrieval and end-to-end RAG evaluation on the Query Nest sample corpus."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import create_app
from backend.services import LLMServiceError
from config import Config


def run_benchmark(run_llm: bool = True) -> dict:
    bench_path = ROOT_DIR / "evaluation" / "benchmark_questions.json"
    out_path = ROOT_DIR / "evaluation" / "evaluation_results.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="qn_eval_", ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)

        class EvalConfig(Config):
            STORAGE_DIR = tmp_path / "storage"
            UPLOAD_DIR = STORAGE_DIR / "uploads"
            CHROMA_DIR = STORAGE_DIR / "chroma"
            DATABASE_DIR = STORAGE_DIR / "database"
            DB_PATH = DATABASE_DIR / "eval.db"
            CHROMA_COLLECTION = "eval_collection"

        app = create_app(EvalConfig)
        ext = app.extensions["query_nest"]
        ingestion = ext["ingestion"]
        retriever = ext["retriever"]
        evidence_engine = ext["evidence_engine"]
        claim_verifier = ext["claim_verifier"]
        llm = ext["llm"]

        ingestion.load_sample_corpus(Config.SAMPLE_CORPUS_DIR)

        retrieval_hits = 0
        reciprocal_ranks: list[float] = []
        retrieval_latencies: list[float] = []
        e2e_latencies: list[float] = []
        citation_valid_checks = 0
        citation_total_checks = 0
        qa_details = []

        for case in bench["retrieval_and_qa_cases"]:
            r_res = retriever.retrieve(case["question"], top_k=5)
            retrieval_latencies.append(r_res.latency_ms)

            hit_rank = 0
            for rank, chunk in enumerate(r_res.chunks, start=1):
                if chunk.filename == case["expected_filename"] and any(
                    kw.lower() in chunk.text.lower() for kw in case["expected_keywords"]
                ):
                    hit_rank = rank
                    break
            matched = hit_rank > 0
            if matched:
                retrieval_hits += 1
                reciprocal_ranks.append(1.0 / hit_rank)
            else:
                reciprocal_ranks.append(0.0)

            detail = {
                "id": case["id"],
                "question": case["question"],
                "recall_at_5_hit": matched,
                "hit_rank": hit_rank or None,
                "retrieval_latency_ms": r_res.latency_ms,
                "top_files": [c.filename for c in r_res.chunks],
            }

            if run_llm and llm.is_configured:
                t0 = time.perf_counter()
                try:
                    ans = evidence_engine.answer_question(case["question"], mode="direct")
                    e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    e2e_latencies.append(e2e_ms)
                    stripped = ans["telemetry"].get("stripped_invalid_citations", [])
                    has_cits = len(ans.get("citations", [])) > 0
                    citation_total_checks += 1
                    if has_cits and len(stripped) == 0:
                        citation_valid_checks += 1
                    detail["e2e_latency_ms"] = e2e_ms
                    detail["citation_count"] = len(ans.get("citations", []))
                    detail["stripped_invalid_citations"] = stripped
                except LLMServiceError as exc:
                    detail["llm_error"] = str(exc)

            qa_details.append(detail)

        claim_correct = 0
        claim_details = []
        if run_llm and llm.is_configured:
            for ccase in bench["claim_verification_cases"]:
                try:
                    res = claim_verifier.verify_claim(ccase["claim"])
                    ok = res["verdict"] == ccase["expected_verdict"]
                    if ok:
                        claim_correct += 1
                    claim_details.append(
                        {
                            "id": ccase["id"],
                            "claim": ccase["claim"],
                            "expected": ccase["expected_verdict"],
                            "predicted": res["verdict"],
                            "correct": ok,
                            "latency_ms": res.get("latency_ms"),
                        }
                    )
                except LLMServiceError as exc:
                    claim_details.append(
                        {
                            "id": ccase["id"],
                            "claim": ccase["claim"],
                            "expected": ccase["expected_verdict"],
                            "predicted": "ERROR",
                            "correct": False,
                            "error": str(exc),
                        }
                    )

        n_q = len(bench["retrieval_and_qa_cases"])
        n_c = len(claim_details)
        warm_latencies = retrieval_latencies[1:] if len(retrieval_latencies) > 1 else retrieval_latencies
        summary = {
            "total_questions": n_q,
            "recall_at_5": round(retrieval_hits / n_q, 3) if n_q else 0.0,
            "mrr_at_5": round(sum(reciprocal_ranks) / n_q, 3) if n_q else 0.0,
            "avg_retrieval_latency_ms": round(
                sum(retrieval_latencies) / len(retrieval_latencies), 2
            )
            if retrieval_latencies
            else 0.0,
            "warm_retrieval_latency_ms": round(
                sum(warm_latencies) / len(warm_latencies), 2
            )
            if warm_latencies
            else 0.0,
            "citation_validity_rate": round(
                citation_valid_checks / citation_total_checks, 3
            )
            if citation_total_checks
            else None,
            "claim_accuracy": round(claim_correct / n_c, 3) if n_c else None,
            "avg_e2e_latency_ms": round(sum(e2e_latencies) / len(e2e_latencies), 2)
            if e2e_latencies
            else None,
            "llm_evaluated": bool(run_llm and llm.is_configured),
        }

        output = {
            "run_timestamp": datetime.now(timezone.utc).isoformat(),
            "summary": summary,
            "qa_details": qa_details,
            "claim_details": claim_details,
        }
        out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return output


if __name__ == "__main__":
    skip_llm = "--retrieval-only" in sys.argv
    run_benchmark(run_llm=not skip_llm)
