from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.common.embedder import SentenceEmbedder
from src.common.faiss_repo import (
    FaissPoint,
    FaissRepo,
    OptionVectorRecord,
    QuestionCorrectRecord,
)
from src.common.index_lock import IndexLock
from src.common.mysql_repo import MySQLConfig, MySQLRepo
from src.common.text_normalize import canonicalize_question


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
    parser = argparse.ArgumentParser(description="Build FAISS index from MySQL questions")
    parser.add_argument("--batch-size", type=int, default=int(os.getenv("BATCH_SIZE", "2000")))
    parser.add_argument("--encode-batch-size", type=int, default=int(os.getenv("ENCODE_BATCH_SIZE", "64")))
    parser.add_argument("--state-file", type=Path, default=Path(".state.json"))
    parser.add_argument("--start-id", type=int, default=None)
    parser.add_argument("--reset-state", action="store_true")
    parser.add_argument("--rebuild-index", action="store_true")
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    state = {} if args.reset_state else _load_state(args.state_file)
    if args.rebuild_index:
        after_id = max((args.start_id or 1) - 1, 0)
    elif args.start_id is not None:
        after_id = max(args.start_id - 1, 0)
    else:
        after_id = int(state.get("build_index_last_id", 0))

    mysql_repo = MySQLRepo(MySQLConfig.from_env())
    embedder = SentenceEmbedder(
        model_name=os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
        batch_size=args.encode_batch_size,
    )
    faiss_repo = FaissRepo.from_env()
    lock = IndexLock.default()
    timeout_raw = float(os.getenv("INDEX_LOCK_TIMEOUT_SEC", "0"))
    timeout = None if timeout_raw <= 0 else timeout_raw
    if not lock.acquire(blocking=True, timeout_sec=timeout):
        raise RuntimeError("index is busy, try later")
    try:
        faiss_repo.ensure_indexes(vector_size=embedder.dimension, rebuild=args.rebuild_index)
    except Exception:
        lock.release()
        faiss_repo.close()
        mysql_repo.close()
        raise

    try:
        if not args.rebuild_index:
            total_indexed = faiss_repo.count_points()
            total_opt = faiss_repo.count_option_vector_questions()
            total_correct = faiss_repo.count_question_correct_rows()
            if total_indexed > 0 and (total_opt < total_indexed or total_correct < total_indexed) and after_id > 0:
                logger.warning(
                    (
                        "Detected incomplete auxiliary metadata in meta.sqlite "
                        "(question_index=%d option_vectors_q=%d question_correct=%d). "
                        "Restarting scan from beginning to backfill missing option/correct vectors."
                    ),
                    total_indexed,
                    total_opt,
                    total_correct,
                )
                after_id = 0
    except Exception:
        lock.release()
        faiss_repo.close()
        mysql_repo.close()
        raise

    logger.info("Starting index build from id > %d", after_id)
    total = 0
    total_inserted = 0
    total_aux_backfilled = 0
    total_skipped = 0
    started = time.time()

    try:
        while True:
            t0 = time.time()
            questions = mysql_repo.fetch_questions_chunk(after_id=after_id, limit=args.batch_size)
            if not questions:
                break

            qids = [int(row["id"]) for row in questions]
            existing = faiss_repo.get_existing_question_ids(qids)
            has_option_vectors = faiss_repo.get_question_ids_with_option_vectors(qids)
            has_question_correct = faiss_repo.get_question_ids_with_question_correct(qids)

            new_rows = [row for row in questions if int(row["id"]) not in existing]
            aux_rows = [
                row
                for row in questions
                if int(row["id"]) in existing
                and (
                    int(row["id"]) not in has_option_vectors
                    or int(row["id"]) not in has_question_correct
                )
            ]
            rows_to_process = new_rows + aux_rows

            inserted = 0
            backfilled_aux = 0
            skipped = len(existing)
            if rows_to_process:
                selected_ids = [int(row["id"]) for row in rows_to_process]
                options_by_qid = mysql_repo.fetch_options_for_questions(selected_ids)
                canonical_questions = [
                    canonicalize_question(question_row=row, option_rows=options_by_qid.get(int(row["id"]), []))
                    for row in rows_to_process
                ]
                canonical_by_qid = {item.question_id: item for item in canonical_questions}

                new_qids = [int(row["id"]) for row in new_rows]
                new_canonicals = [canonical_by_qid[qid] for qid in new_qids if qid in canonical_by_qid]

                if new_canonicals:
                    stem_texts = [item.stem for item in new_canonicals]
                    opts_texts = [item.options_block for item in new_canonicals]
                    full_texts = [item.full_text for item in new_canonicals]

                    stem_emb = embedder.encode(stem_texts)
                    opts_emb = embedder.encode(opts_texts)
                    full_emb = embedder.encode(full_texts)

                    points: list[FaissPoint] = []
                    for idx, canonical in enumerate(new_canonicals):
                        payload = {
                            "question_id": canonical.question_id,
                            "type": canonical.qtype,
                            "subject_id": canonical.subject_id,
                            "chapter_id": canonical.chapter_id,
                            "topic_id": canonical.topic_id,
                            "correct_letter": canonical.correct_letter or None,
                            "answer_key": canonical.answer_key or None,
                            "correct_text": canonical.correct_text or None,
                            "stem_text": canonical.stem,
                            "options_lines": canonical.options_lines,
                        }
                        points.append(
                            FaissPoint(
                                question_id=canonical.question_id,
                                stem_vec=stem_emb[idx],
                                opts_vec=opts_emb[idx],
                                full_vec=full_emb[idx],
                                payload=payload,
                            )
                        )
                    result = faiss_repo.upsert_points(points=points, allow_update=False)
                    inserted = int(result.get("inserted", 0))
                    skipped += int(result.get("skipped", 0))

                option_texts: list[str] = []
                option_meta: list[tuple[int, str, str]] = []
                for canonical in canonical_questions:
                    for opt in canonical.option_items:
                        option_texts.append(opt.answer)
                        option_meta.append((canonical.question_id, opt.sl_no, opt.answer))

                option_records: list[OptionVectorRecord] = []
                option_vec_by_qid_sl: dict[tuple[int, str], Any] = {}
                if option_texts:
                    option_emb = embedder.encode(option_texts)
                    for idx, (qid, sl_no, text) in enumerate(option_meta):
                        option_records.append(
                            OptionVectorRecord(
                                question_id=qid,
                                sl_no=sl_no,
                                option_text=text,
                                option_vec=option_emb[idx],
                            )
                        )
                        option_vec_by_qid_sl[(qid, sl_no.upper())] = option_emb[idx]
                    faiss_repo.upsert_option_vectors(option_records)

                correct_records: list[QuestionCorrectRecord] = []
                for canonical in canonical_questions:
                    if canonical.qtype == 2:
                        correct_vec = option_vec_by_qid_sl.get(
                            (canonical.question_id, (canonical.correct_letter or "").upper())
                        )
                        correct_records.append(
                            QuestionCorrectRecord(
                                question_id=canonical.question_id,
                                qtype=canonical.qtype,
                                correct_letter=canonical.correct_letter or None,
                                correct_text=canonical.correct_text or None,
                                correct_vec=correct_vec,
                                answer_key=None,
                            )
                        )
                    elif canonical.qtype == 1:
                        correct_records.append(
                            QuestionCorrectRecord(
                                question_id=canonical.question_id,
                                qtype=canonical.qtype,
                                correct_letter=None,
                                correct_text=None,
                                correct_vec=None,
                                answer_key=canonical.answer_key or None,
                            )
                        )
                if correct_records:
                    faiss_repo.upsert_question_correct(correct_records)

                backfilled_aux = len(aux_rows)

            after_id = qids[-1]
            state["build_index_last_id"] = after_id
            _save_state(args.state_file, state)

            total += len(questions)
            total_inserted += inserted
            total_aux_backfilled += backfilled_aux
            total_skipped += skipped
            elapsed_chunk = time.time() - t0
            logger.info(
                "Indexed batch size=%d inserted=%d aux_backfilled=%d skipped_existing=%d last_id=%d chunk_time=%.2fs total_seen=%d",
                len(questions),
                inserted,
                backfilled_aux,
                skipped,
                after_id,
                elapsed_chunk,
                total,
            )
    finally:
        lock.release()
        faiss_repo.close()
        mysql_repo.close()

    elapsed = time.time() - started
    speed = total / elapsed if elapsed > 0 else 0.0
    logger.info(
        "Index build complete. total_seen=%d inserted=%d aux_backfilled=%d skipped_existing=%d elapsed=%.2fs throughput=%.2f q/s final_last_id=%d",
        total,
        total_inserted,
        total_aux_backfilled,
        total_skipped,
        elapsed,
        speed,
        after_id,
    )


if __name__ == "__main__":
    main()
