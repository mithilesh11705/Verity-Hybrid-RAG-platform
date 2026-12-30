from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.api.schemas import RetrievalStrategy
from app.config import get_settings
from app.db.models import EvalRun
from app.db.rls import set_tenant_context
from app.ingest.embedder import build_embedder
from app.retrieval.rerank import build_reranker
from app.retrieval.service import RetrievalService
from evals.metrics import EvidenceTarget, mean, mrr_at_k, percentile, recall_at_k

STRATEGIES: tuple[RetrievalStrategy, ...] = ("dense", "bm25", "hybrid", "hybrid_rerank")


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    split: str
    qtype: str
    question: str
    answerable: bool
    evidence: list[EvidenceTarget]


def load_golden_set(path: Path, split: str = "tune") -> list[EvalQuestion]:
    questions: list[EvalQuestion] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        if split != "all" and raw.get("split") != split:
            continue
        targets = [
            EvidenceTarget(
                filename=e["filename"],
                page=int(e["page"]),
                answer_span=e["answer_span"],
            )
            for e in raw.get("evidence", [])
        ]
        questions.append(
            EvalQuestion(
                id=raw["id"],
                split=raw["split"],
                qtype=raw.get("type", "general"),
                question=raw["question"],
                answerable=bool(raw.get("answerable", True)),
                evidence=targets,
            )
        )
    return questions


def get_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()[:40]
    except Exception:
        return "unknown"


async def run_eval(
    tenant_id: uuid.UUID,
    dataset_path: Path,
    split: str,
    strategies: list[RetrievalStrategy],
    top_k: int,
    output_dir: Path,
    save_db: bool,
) -> dict[str, dict[str, float]]:
    settings = get_settings()
    questions = load_golden_set(dataset_path, split=split)
    if not questions:
        raise ValueError(f"No questions found in {dataset_path} for split='{split}'.")

    engine = create_async_engine(settings.database_url, future=True)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    embedder = build_embedder(settings, redis=None)
    reranker = build_reranker(settings)
    retrieval = RetrievalService(embedder=embedder, reranker=reranker, settings=settings)

    git_sha = get_git_sha()
    summary: dict[str, dict[str, float]] = {}

    async with factory() as session:
        for strategy in strategies:
            recalls: list[float] = []
            mrrs: list[float] = []
            latencies: list[float] = []

            async with session.begin():
                await set_tenant_context(session, tenant_id)
                for item in questions:
                    if not item.answerable:
                        continue
                    outcome = await retrieval.search(
                        session=session,
                        query=item.question,
                        top_k=top_k,
                        strategy=strategy,
                    )
                    tuples = [(c.filename, c.page, c.text) for c in outcome.chunks]
                    recalls.append(recall_at_k(tuples, item.evidence, k=top_k))
                    mrrs.append(mrr_at_k(tuples, item.evidence, k=top_k))
                    latencies.append(outcome.stage_latencies_ms.get("total_ms", 0.0))

            metrics = {
                f"recall@{top_k}": round(mean(recalls), 4),
                f"mrr@{top_k}": round(mean(mrrs), 4),
                "p50_ms": round(percentile(latencies, 50), 2),
                "p99_ms": round(percentile(latencies, 99), 2),
                "num_answerable": float(len(recalls)),
            }
            summary[strategy] = metrics

            if save_db:
                async with session.begin():
                    session.add(
                        EvalRun(
                            git_sha=git_sha,
                            dataset_split=split,
                            strategy=strategy,
                            config={
                                "embedding_model": settings.embedding_model,
                                "reranker_model": settings.reranker_model,
                                "chunk_size_tokens": settings.chunk_size_tokens,
                                "chunk_overlap_tokens": settings.chunk_overlap_tokens,
                                "rrf_k": settings.rrf_k,
                                "top_k": top_k,
                            },
                            metrics=metrics,
                        )
                    )

    await engine.dispose()

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_file = output_dir / f"eval_{split}_{git_sha[:8]}_{stamp}.json"
    payload_str = json.dumps(
        {
            "git_sha": git_sha,
            "split": split,
            "top_k": top_k,
            "timestamp": stamp,
            "results": summary,
        },
        indent=2,
    )
    await asyncio.to_thread(output_dir.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(out_file.write_text, payload_str, "utf-8")

    print(f"\nEvaluation complete (split={split}, git_sha={git_sha[:8]})")
    print(
        f"{'Strategy':<16} {'Recall@' + str(top_k):<12} {'MRR@' + str(top_k):<10} {'p50 (ms)':<10} {'p99 (ms)':<10}"
    )
    print("-" * 60)
    for strat, m in summary.items():
        print(
            f"{strat:<16} {m[f'recall@{top_k}']:<12.4f} {m[f'mrr@{top_k}']:<10.4f} "
            f"{m['p50_ms']:<10.2f} {m['p99_ms']:<10.2f}"
        )
    print(f"\nSaved artifact: {out_file}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Verity retrieval evaluation harness.")
    parser.add_argument("--tenant-id", required=True, type=uuid.UUID)
    parser.add_argument("--dataset", type=Path, default=Path("evals/golden_set.jsonl"))
    parser.add_argument("--split", choices=["tune", "holdout", "all"], default="tune")
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=Path("evals/results"))
    parser.add_argument("--save-db", action="store_true")
    args = parser.parse_args()
    asyncio.run(
        run_eval(
            tenant_id=args.tenant_id,
            dataset_path=args.dataset,
            split=args.split,
            strategies=args.strategies,
            top_k=args.top_k,
            output_dir=args.output_dir,
            save_db=args.save_db,
        )
    )


if __name__ == "__main__":
    main()
