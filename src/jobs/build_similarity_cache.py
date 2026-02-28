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
from src.common.index_lock import IndexLock
from src.common.mysql_repo import MySQLConfig, MySQLRepo
from src.common.scoring import rerank_sba_candidate, rerank_tf_candidate, to_pct


logger = logging.getLogger(__name__)


def _load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.exception("Failed to read state file %s, starting from empty state", path)
        return {}


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _build_filters(args: argparse.Namespace) -> dict[str, int]:
    filters: dict[str, int] = {}
    if args.subject_id is not None:
        filters["subject_id"] = int(args.subject_id)
    if args.chapter_id is not None:
        filters["chapter_id"] = int(args.chapter_id)
    if args.topic_id is not None:
        filters["topic_id"] = int(args.topic_id)
    return filters


def _fail_fast_check_data_files(data_dir: Path) -> None:
    required = [
        data_dir / "meta.sqlite",
        data_dir / "full.index",
        data_dir / "stem.index",
        data_dir / "opts.index",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        joined = "\n - ".join(missing)
        raise FileNotFoundError("FAISS storage files are missing. Run build_index first.\n - " + joined)


def _attach_tf_labels(option_items: list[dict[str, Any]], answer_key: str | None) -> list[dict[str, Any]]:
    key = str(answer_key or "").strip().upper()
    sorted_items = sorted(option_items, key=lambda x: str(x.get("sl_no") or ""))
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(sorted_items):
        label = key[idx] if idx < len(key) else ""
        out.append(
            {
                "sl_no": item.get("sl_no"),
                "option_text": item.get("option_text"),
                "vec": item.get("vec"),
                "label": label,
            }
        )
    return out


def _compute_shortlist_size(top_k: int, search_k: int, multiplier: int, min_k: int, max_k: int) -> int:
    base = max(int(top_k) * max(1, int(multiplier)), int(min_k), int(search_k))
    return max(1, min(base, int(max_k)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build MySQL question_similarity_cache using FAISS shortlist + permutation rerank"
    )
    parser.add_argument("--batch-size", type=int, default=int(os.getenv("SIM_CACHE_BATCH_SIZE", "500")))
    parser.add_argument("--search-k", type=int, default=80)
    parser.add_argument("--store-k", type=int, default=20)
    parser.add_argument("--min-final-score", type=float, default=0.80)
    parser.add_argument("--subject-id", type=int, default=None)
    parser.add_argument("--chapter-id", type=int, default=None)
    parser.add_argument("--topic-id", type=int, default=None)
    parser.add_argument("--type", dest="qtype", type=int, default=None)
    parser.add_argument("--state-file", type=Path, default=Path(".state.json"))
    parser.add_argument("--start-id", type=int, default=None)
    parser.add_argument("--reset-state", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--progress-every", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    data_dir = Path(os.getenv("DATA_DIR", "data"))
    _fail_fast_check_data_files(data_dir=data_dir)

    state = {} if args.reset_state else _load_state(args.state_file)
    if args.start_id is not None:
        after_id = max(args.start_id - 1, 0)
    else:
        after_id = int(state.get("similarity_cache_last_id", 0))

    faiss_multiplier = int(os.getenv("FAISS_SEARCH_MULTIPLIER", "10"))
    shortlist_min = int(os.getenv("FAISS_SHORTLIST_MIN", "200"))
    shortlist_max = int(os.getenv("FAISS_SHORTLIST_MAX", "400"))

    sba_weight_stem = float(os.getenv("SBA_SCORE_WEIGHT_STEM", "0.60"))
    sba_weight_correct = float(os.getenv("SBA_SCORE_WEIGHT_CORRECT", "0.25"))
    sba_weight_opts = float(os.getenv("SBA_SCORE_WEIGHT_OPTS", "0.15"))
    sba_min_correct = float(os.getenv("SBA_MIN_CORRECT_SCORE", "0.85"))
    sba_min_stem = float(os.getenv("SBA_MIN_STEM_SCORE", "0.75"))

    tf_weight_stem = float(os.getenv("TF_SCORE_WEIGHT_STEM", "0.45"))
    tf_weight_opts = float(os.getenv("TF_SCORE_WEIGHT_OPTS", "0.55"))
    tf_weight_true = float(os.getenv("TF_WEIGHT_TRUE", "0.60"))
    tf_weight_false = float(os.getenv("TF_WEIGHT_FALSE", "0.40"))
    tf_min_opt = float(os.getenv("TF_MIN_OPT_SCORE", "0.80"))

    filters = _build_filters(args)
    lock = IndexLock.default()
    timeout_raw = float(os.getenv("INDEX_LOCK_TIMEOUT_SEC", "0"))
    timeout = None if timeout_raw <= 0 else timeout_raw
    if not lock.acquire(blocking=True, timeout_sec=timeout):
        raise RuntimeError("index is busy, try later")

    faiss_repo = FaissRepo.from_env()
    try:
        faiss_repo.ensure_indexes(vector_size=None, rebuild=False)
        if faiss_repo.count_points() == 0:
            raise RuntimeError("FAISS meta.sqlite has zero points. Run build_index first.")
        total_points = faiss_repo.count_points()
        total_opt = faiss_repo.count_option_vector_questions()
        total_correct = faiss_repo.count_question_correct_rows()
        if total_opt < total_points or total_correct < total_points:
            logger.warning(
                (
                    "meta.sqlite has partial reranking metadata "
                    "(question_index=%d, option_vectors_q=%d, question_correct=%d). "
                    "Questions missing option/correct metadata will be skipped."
                ),
                total_points,
                total_opt,
                total_correct,
            )
    except Exception:
        lock.release()
        faiss_repo.close()
        raise

    mysql_repo: MySQLRepo | None = None
    if not args.dry_run:
        mysql_repo = MySQLRepo(MySQLConfig.from_env())

    processed = 0
    inserted_rows = 0
    skipped_missing_source = 0
    skipped_cross_type = 0
    skipped_invalid_query = 0
    loop_started = time.time()
    total_q_time = 0.0

    logger.info(
        (
            "Starting build_similarity_cache from id > %d | store_k=%d search_k=%d min_final=%.3f "
            "shortlist(mult=%d,min=%d,max=%d) dry_run=%s filters=%s"
        ),
        after_id,
        args.store_k,
        args.search_k,
        args.min_final_score,
        faiss_multiplier,
        shortlist_min,
        shortlist_max,
        args.dry_run,
        filters or "{}",
    )

    try:
        while True:
            batch_ids = faiss_repo.fetch_question_ids_chunk(after_id=after_id, limit=args.batch_size)
            if not batch_ids:
                break

            for qid in batch_ids:
                q_started = time.time()
                source = faiss_repo.get_point(question_id=qid, with_vectors=True)
                source_correct = faiss_repo.get_question_correct(qid)
                source_options = faiss_repo.get_option_vectors(qid)
                if source is None or source_correct is None or not source_options:
                    skipped_missing_source += 1
                    after_id = qid
                    state["similarity_cache_last_id"] = after_id
                    _save_state(args.state_file, state)
                    continue

                source_payload = source["payload"]
                source_vectors = source["vectors"]
                source_full = source_vectors.get("full")
                source_stem = source_vectors.get("stem")
                query_type = _as_int(source_payload.get("type"), 0)
                if query_type not in (1, 2):
                    skipped_invalid_query += 1
                    after_id = qid
                    state["similarity_cache_last_id"] = after_id
                    _save_state(args.state_file, state)
                    continue
                if args.qtype is not None and query_type != int(args.qtype):
                    after_id = qid
                    state["similarity_cache_last_id"] = after_id
                    _save_state(args.state_file, state)
                    continue
                if source_full is None or source_stem is None:
                    skipped_missing_source += 1
                    after_id = qid
                    state["similarity_cache_last_id"] = after_id
                    _save_state(args.state_file, state)
                    continue

                shortlist_n = _compute_shortlist_size(
                    top_k=args.store_k,
                    search_k=args.search_k,
                    multiplier=faiss_multiplier,
                    min_k=shortlist_min,
                    max_k=shortlist_max,
                )
                query_filters = dict(filters)
                query_filters["type"] = query_type
                hits = faiss_repo.search_full(
                    query_vec=source_full,
                    top_k=shortlist_n,
                    filters=query_filters,
                    oversample_factor=1,
                    exclude_ids={qid},
                )

                candidate_ids = [int(hit["question_id"]) for hit in hits]
                candidate_vectors = faiss_repo.get_vectors_by_ids(candidate_ids)
                candidate_correct = faiss_repo.get_question_correct_by_ids(candidate_ids)
                candidate_options = faiss_repo.get_option_vectors_by_ids(candidate_ids)

                query_answer_key = source_correct.get("answer_key")
                query_correct_letter = source_correct.get("correct_letter")
                query_correct_vec = source_correct.get("correct_vec")
                if query_type == 1:
                    query_option_items = _attach_tf_labels(source_options, query_answer_key)
                    if not query_answer_key:
                        skipped_invalid_query += 1
                        after_id = qid
                        state["similarity_cache_last_id"] = after_id
                        _save_state(args.state_file, state)
                        continue
                else:
                    query_option_items = source_options
                    if query_correct_vec is None:
                        skipped_invalid_query += 1
                        after_id = qid
                        state["similarity_cache_last_id"] = after_id
                        _save_state(args.state_file, state)
                        continue

                candidates: list[dict[str, Any]] = []
                for hit in hits:
                    candidate_id = int(hit["question_id"])
                    payload = hit.get("payload") or {}
                    candidate_type = _as_int(payload.get("type"), 0)
                    if candidate_type != query_type:
                        skipped_cross_type += 1
                        continue

                    cand_vec = candidate_vectors.get(candidate_id, {})
                    cand_stem = cand_vec.get("stem")
                    cand_corr = candidate_correct.get(candidate_id)
                    cand_opts = candidate_options.get(candidate_id, [])
                    if cand_stem is None or cand_corr is None or not cand_opts:
                        continue

                    score_full = float(hit["score_full"])
                    if query_type == 2:
                        reranked = rerank_sba_candidate(
                            score_full=score_full,
                            query_stem_vec=source_stem,
                            query_correct_vec=query_correct_vec,
                            query_option_items=query_option_items,
                            query_correct_letter=query_correct_letter,
                            cand_stem_vec=cand_stem,
                            cand_correct_vec=cand_corr.get("correct_vec"),
                            cand_option_items=cand_opts,
                            cand_correct_letter=cand_corr.get("correct_letter"),
                            weight_stem=sba_weight_stem,
                            weight_correct=sba_weight_correct,
                            weight_opts=sba_weight_opts,
                            min_correct_score=sba_min_correct,
                            min_stem_score=sba_min_stem,
                        )
                    else:
                        cand_answer_key = cand_corr.get("answer_key")
                        cand_option_items = _attach_tf_labels(cand_opts, cand_answer_key)
                        reranked = rerank_tf_candidate(
                            score_full=score_full,
                            query_stem_vec=source_stem,
                            query_option_items=query_option_items,
                            cand_stem_vec=cand_stem,
                            cand_option_items=cand_option_items,
                            weight_stem=tf_weight_stem,
                            weight_opts=tf_weight_opts,
                            weight_true=tf_weight_true,
                            weight_false=tf_weight_false,
                            min_opt_score=tf_min_opt,
                        )

                    if reranked is None:
                        continue
                    if float(reranked["score_final"]) < float(args.min_final_score):
                        continue

                    candidates.append(
                        {
                            "type": query_type,
                            "similar_question_id": candidate_id,
                            "score_final": float(reranked["score_final"]),
                            "score_full": float(reranked["score_full"]),
                            "score_stem": float(reranked["score_stem"]),
                            "score_opts": float(reranked["score_opts"]),
                            "score_ans": float(reranked["score_ans"]),
                            "pct_final": to_pct(reranked["score_final"]),
                            "pct_full": to_pct(reranked["score_full"]),
                            "pct_stem": to_pct(reranked["score_stem"]),
                            "pct_opts": to_pct(reranked["score_opts"]),
                            "pct_ans": to_pct(reranked["score_ans"]),
                        }
                    )

                candidates.sort(key=lambda x: (x["score_final"], x["score_stem"]), reverse=True)
                top_candidates = candidates[: args.store_k]

                if mysql_repo is not None:
                    mysql_repo.replace_question_similarity_cache(
                        question_id=qid,
                        similarities=top_candidates,
                    )

                processed += 1
                inserted_rows += len(top_candidates)
                total_q_time += (time.time() - q_started)

                after_id = qid
                state["similarity_cache_last_id"] = after_id
                _save_state(args.state_file, state)

                if processed % max(1, args.progress_every) == 0:
                    logger.info(
                        "Progress processed=%d inserted_rows=%d avg_time_per_question=%.4fs last_id=%d",
                        processed,
                        inserted_rows,
                        total_q_time / processed,
                        after_id,
                    )
    finally:
        lock.release()
        faiss_repo.close()
        if mysql_repo is not None:
            mysql_repo.close()

    elapsed = time.time() - loop_started
    logger.info(
        (
            "Completed build_similarity_cache processed=%d inserted_rows=%d skipped_missing=%d "
            "skipped_cross_type=%d skipped_invalid_query=%d elapsed=%.2fs avg_time=%.4fs last_id=%d"
        ),
        processed,
        inserted_rows,
        skipped_missing_source,
        skipped_cross_type,
        skipped_invalid_query,
        elapsed,
        (total_q_time / processed) if processed > 0 else 0.0,
        after_id,
    )


if __name__ == "__main__":
    main()
