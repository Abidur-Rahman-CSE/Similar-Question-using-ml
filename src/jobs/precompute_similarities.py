from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.common.faiss_repo import FaissRepo
from src.common.embedder import SentenceEmbedder
from src.common.mysql_repo import MySQLConfig, MySQLRepo
from src.common.scoring import compute_answer_score, compute_final_score, cosine_similarity


logger = logging.getLogger(__name__)


def _load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.exception("Failed to read state file %s, starting from scratch", path)
        return {}


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute top-K similar questions into MySQL")
    parser.add_argument("--batch-size", type=int, default=int(os.getenv("PRECOMPUTE_BATCH_SIZE", "400")))
    parser.add_argument("--search-k", type=int, default=50)
    parser.add_argument("--store-k", type=int, default=20)
    parser.add_argument("--min-final-score", type=float, default=0.80)
    parser.add_argument("--subject-id", type=int, default=None)
    parser.add_argument("--chapter-id", type=int, default=None)
    parser.add_argument("--topic-id", type=int, default=None)
    parser.add_argument("--state-file", type=Path, default=Path(".state.json"))
    parser.add_argument("--start-id", type=int, default=None)
    parser.add_argument("--reset-state", action="store_true")
    return parser.parse_args()


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def main() -> None:
    load_dotenv()
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    state = {} if args.reset_state else _load_state(args.state_file)
    if args.start_id is not None:
        after_id = max(args.start_id - 1, 0)
    else:
        after_id = int(state.get("precompute_last_id", 0))

    weight_full = float(os.getenv("SCORE_WEIGHT_FULL", "0.60"))
    weight_stem = float(os.getenv("SCORE_WEIGHT_STEM", "0.25"))
    weight_opts = float(os.getenv("SCORE_WEIGHT_OPTS", "0.15"))

    mysql_repo = MySQLRepo(MySQLConfig.from_env())
    embedder = SentenceEmbedder(
        model_name=os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
        batch_size=int(os.getenv("ENCODE_BATCH_SIZE", "64")),
    )
    faiss_repo = FaissRepo.from_env()
    faiss_repo.ensure_indexes(vector_size=embedder.dimension, rebuild=False)

    total_questions = 0
    total_pairs = 0
    started = time.time()
    precompute_filters = {
        "subject_id": args.subject_id,
        "chapter_id": args.chapter_id,
        "topic_id": args.topic_id,
    }
    logger.info("Starting similarity precompute from id > %d", after_id)

    try:
        while True:
            question_ids = mysql_repo.fetch_question_ids_chunk(after_id=after_id, limit=args.batch_size)
            if not question_ids:
                break

            for qid in question_ids:
                source = faiss_repo.get_point(question_id=qid, with_vectors=True)
                if source is None:
                    logger.warning("Skipping question_id=%d because it is not indexed in FAISS", qid)
                    after_id = qid
                    state["precompute_last_id"] = after_id
                    _save_state(args.state_file, state)
                    continue

                source_payload = source.get("payload") or {}
                source_vectors = source["vectors"]
                source_full = source_vectors.get("full")
                source_stem = source_vectors.get("stem")
                source_opts = source_vectors.get("opts")
                if source_full is None:
                    logger.warning("Skipping question_id=%d because full vector is missing", qid)
                    after_id = qid
                    state["precompute_last_id"] = after_id
                    _save_state(args.state_file, state)
                    continue

                candidates: list[dict[str, Any]] = []
                query_type = _to_int(source_payload.get("type"), 0)
                if query_type not in (1, 2):
                    logger.warning("Skipping question_id=%d due to invalid source type: %s", qid, query_type)
                    after_id = qid
                    state["precompute_last_id"] = after_id
                    _save_state(args.state_file, state)
                    continue

                query_filters = dict(precompute_filters)
                query_filters["type"] = query_type
                hits = faiss_repo.search_full(
                    query_vec=source_full,
                    top_k=args.search_k + 1,
                    filters=query_filters,
                    exclude_ids={qid},
                )
                candidate_ids = [int(hit["question_id"]) for hit in hits]
                candidate_vectors = faiss_repo.get_vectors_by_ids(candidate_ids)

                query_letter = str(source_payload.get("correct_letter") or "")
                query_answer_key = str(source_payload.get("answer_key") or "")

                ignored_cross_type = 0
                for hit in hits:
                    candidate_id = int(hit["question_id"])
                    payload = hit.get("payload") or {}
                    vectors = candidate_vectors.get(candidate_id, {})
                    if not vectors:
                        continue
                    candidate_type = _to_int(payload.get("type"), 0)
                    if candidate_type != query_type:
                        ignored_cross_type += 1
                        continue

                    score_full = float(hit["score_full"])
                    score_stem = cosine_similarity(source_stem, vectors.get("stem"))
                    score_opts = cosine_similarity(source_opts, vectors.get("opts"))
                    score_ans = compute_answer_score(
                        query_type=query_type,
                        query_correct_letter=query_letter,
                        query_answer_key=query_answer_key,
                        candidate_payload=payload,
                    )
                    score_final = compute_final_score(
                        score_full=score_full,
                        score_stem=score_stem,
                        score_opts=score_opts,
                        weight_full=weight_full,
                        weight_stem=weight_stem,
                        weight_opts=weight_opts,
                    )

                    if score_final < args.min_final_score:
                        continue

                    candidates.append(
                        {
                            "similar_question_id": candidate_id,
                            "score_final": score_final,
                            "score_full": score_full,
                            "score_stem": score_stem,
                            "score_opts": score_opts,
                            "score_ans": score_ans,
                        }
                    )

                candidates.sort(key=lambda x: (x["score_final"], x["score_full"]), reverse=True)
                top_candidates = candidates[: args.store_k]
                mysql_repo.replace_question_similarities(question_id=qid, similarities=top_candidates)
                if ignored_cross_type > 0:
                    logger.debug(
                        "Ignored cross-type candidates for question_id=%d count=%d",
                        qid,
                        ignored_cross_type,
                    )

                total_questions += 1
                total_pairs += len(top_candidates)
                after_id = qid
                state["precompute_last_id"] = after_id
                _save_state(args.state_file, state)

            logger.info(
                "Processed batch questions=%d total_questions=%d total_pairs=%d last_id=%d",
                len(question_ids),
                total_questions,
                total_pairs,
                after_id,
            )
    finally:
        faiss_repo.close()
        mysql_repo.close()

    elapsed = time.time() - started
    logger.info(
        "Precompute complete. questions=%d pairs=%d elapsed=%.2fs rate=%.2f q/s final_last_id=%d",
        total_questions,
        total_pairs,
        elapsed,
        (total_questions / elapsed) if elapsed > 0 else 0.0,
        after_id,
    )


if __name__ == "__main__":
    main()
