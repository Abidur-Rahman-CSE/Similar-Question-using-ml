from __future__ import annotations

import logging
import os
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from src.common.embedder import SentenceEmbedder
from src.common.faiss_repo import (
    FaissPoint,
    FaissRepo,
    OptionVectorRecord,
    QuestionCorrectRecord,
)
from src.common.index_lock import IndexLock
from src.common.mysql_repo import MySQLConfig, MySQLRepo
from src.common.scoring import rerank_sba_candidate, rerank_tf_candidate, to_pct
from src.common.text_normalize import canonicalize_question


load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


TOP_K_DEFAULT = int(os.getenv("TOP_K_DEFAULT", "20"))
MODEL_NAME = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

SBA_WEIGHT_STEM = float(os.getenv("SBA_SCORE_WEIGHT_STEM", "0.60"))
SBA_WEIGHT_CORRECT = float(os.getenv("SBA_SCORE_WEIGHT_CORRECT", "0.25"))
SBA_WEIGHT_OPTS = float(os.getenv("SBA_SCORE_WEIGHT_OPTS", "0.15"))
SBA_MIN_CORRECT = float(os.getenv("SBA_MIN_CORRECT_SCORE", "0.85"))
SBA_MIN_STEM = float(os.getenv("SBA_MIN_STEM_SCORE", "0.75"))

TF_WEIGHT_STEM = float(os.getenv("TF_SCORE_WEIGHT_STEM", "0.45"))
TF_WEIGHT_OPTS = float(os.getenv("TF_SCORE_WEIGHT_OPTS", "0.55"))
TF_WEIGHT_TRUE = float(os.getenv("TF_WEIGHT_TRUE", "0.60"))
TF_WEIGHT_FALSE = float(os.getenv("TF_WEIGHT_FALSE", "0.40"))
TF_MIN_OPT = float(os.getenv("TF_MIN_OPT_SCORE", "0.80"))

FAISS_SEARCH_MULTIPLIER = int(os.getenv("FAISS_SEARCH_MULTIPLIER", "10"))
FAISS_SHORTLIST_MIN = int(os.getenv("FAISS_SHORTLIST_MIN", "200"))
FAISS_SHORTLIST_MAX = int(os.getenv("FAISS_SHORTLIST_MAX", "400"))
INDEX_UPSERT_BATCH_SIZE = int(os.getenv("INDEX_UPSERT_BATCH_SIZE", "128"))

mysql_repo = MySQLRepo(MySQLConfig.from_env())
embedder = SentenceEmbedder(model_name=MODEL_NAME, batch_size=int(os.getenv("ENCODE_BATCH_SIZE", "64")))
faiss_repo = FaissRepo.from_env()
faiss_repo.ensure_indexes(vector_size=embedder.dimension, rebuild=False)
index_lock = IndexLock.default()

app = FastAPI(title="Question Similarity API", version="2.0.0")


class SearchFilter(BaseModel):
    subject_id: int | None = None
    chapter_id: int | None = None
    topic_id: int | None = None


class OptionInput(BaseModel):
    sl_no: str
    answer: str
    correct_ans: str | None = None


class SearchRequest(BaseModel):
    question_id: int | None = None
    type: int | None = None
    question_title: str | None = None
    options: list[OptionInput] | None = None
    top_k: int = Field(default=TOP_K_DEFAULT, ge=1, le=200)
    filters: SearchFilter | None = None
    min_score: float = Field(default=0.75, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_input(self) -> "SearchRequest":
        if self.question_id is None and not self.question_title and not self.options:
            raise ValueError("Provide either question_id or raw question fields (question_title/options)")
        return self


class SimilaritySnippet(BaseModel):
    stem: str
    options: list[str]
    correct_text: str | None = None
    answer_key: str | None = None


class SimilarityResult(BaseModel):
    query_type: int
    question_id: int
    type: int
    score_full: float
    score_stem: float
    score_opts: float
    score_ans: float
    score_t: float | None = None
    score_f: float | None = None
    score_final: float
    pct_full: float
    pct_stem: float
    pct_opts: float
    pct_ans: float
    pct_final: float
    subject_id: int | None = None
    chapter_id: int | None = None
    topic_id: int | None = None
    snippet: SimilaritySnippet


class IndexUpsertRequest(BaseModel):
    question_id: int = Field(ge=1)


class IndexBulkUpsertRequest(BaseModel):
    question_ids: list[int] = Field(min_length=1, max_length=5000)


class IndexPerQuestionResult(BaseModel):
    question_id: int
    status: str
    message: str
    type: int | None = None


def _build_shortlist_size(top_k: int) -> int:
    shortlist = max(int(top_k) * max(1, FAISS_SEARCH_MULTIPLIER), FAISS_SHORTLIST_MIN)
    return min(shortlist, FAISS_SHORTLIST_MAX)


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


def _canonical_from_db(question_id: int) -> Any:
    question_row = mysql_repo.fetch_question_by_id(question_id)
    if question_row is None:
        raise HTTPException(status_code=404, detail=f"Question not found: {question_id}")
    option_rows = mysql_repo.fetch_options_for_question(question_id)
    return canonicalize_question(question_row=question_row, option_rows=option_rows)


def _canonical_from_raw(request: SearchRequest) -> Any:
    question_row = {
        "id": 0,
        "type": request.type or 0,
        "question_title": request.question_title or "",
        "question_and_answers": "",
        "correct_ans": None,
        "subject_id": request.filters.subject_id if request.filters else None,
        "chapter_id": request.filters.chapter_id if request.filters else None,
        "topic_id": request.filters.topic_id if request.filters else None,
    }
    option_rows = [
        {"question_id": 0, "sl_no": opt.sl_no, "answer": opt.answer, "correct_ans": opt.correct_ans}
        for opt in (request.options or [])
    ]
    return canonicalize_question(question_row=question_row, option_rows=option_rows)


def _build_query_material(request: SearchRequest) -> dict[str, Any]:
    if request.question_id is not None:
        qid = int(request.question_id)
        point = faiss_repo.get_point(question_id=qid, with_vectors=True)
        qcorr = faiss_repo.get_question_correct(qid)
        qopts = faiss_repo.get_option_vectors(qid)
        if point is not None and qcorr is not None and qopts:
            payload = point["payload"]
            vectors = point["vectors"]
            query_type = int(payload.get("type") or 0)
            return {
                "query_id": qid,
                "query_type": query_type,
                "stem_vec": vectors.get("stem"),
                "full_vec": vectors.get("full"),
                "option_items": qopts,
                "correct": qcorr,
                "stem_text": payload.get("stem_text") or "",
            }

        canonical = _canonical_from_db(qid)
    else:
        if request.type is None:
            raise HTTPException(status_code=400, detail="type is required for raw payload searches")
        canonical = _canonical_from_raw(request)

    query_type = int(canonical.qtype or 0)
    if query_type not in (1, 2):
        if request.question_id is None:
            raise HTTPException(status_code=400, detail="type is required for raw payload searches")
        raise HTTPException(status_code=400, detail=f"Unsupported question type for question_id={request.question_id}")

    stem_full_vectors = embedder.encode([canonical.stem, canonical.full_text])
    option_texts = [opt.answer for opt in canonical.option_items]
    option_vectors = embedder.encode(option_texts) if option_texts else []

    option_items = []
    vec_map: dict[str, Any] = {}
    for idx, opt in enumerate(canonical.option_items):
        vec = option_vectors[idx] if len(option_texts) > 0 else None
        option_items.append({"sl_no": opt.sl_no, "option_text": opt.answer, "vec": vec})
        if vec is not None:
            vec_map[str(opt.sl_no).upper()] = vec

    correct_vec = vec_map.get((canonical.correct_letter or "").upper())
    correct = {
        "question_id": 0,
        "type": query_type,
        "correct_letter": canonical.correct_letter or None,
        "correct_text": canonical.correct_text or None,
        "correct_vec": correct_vec,
        "answer_key": canonical.answer_key or None,
    }
    return {
        "query_id": request.question_id,
        "query_type": query_type,
        "stem_vec": stem_full_vectors[0],
        "full_vec": stem_full_vectors[1],
        "option_items": option_items,
        "correct": correct,
        "stem_text": canonical.stem,
    }


def _acquire_index_lock_or_423() -> IndexLock:
    if not index_lock.acquire(blocking=False):
        raise HTTPException(status_code=423, detail="index is busy, try later")
    return index_lock


def _upsert_questions(question_ids: list[int]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    unique_ids: list[int] = []
    seen: set[int] = set()
    for qid in question_ids:
        q = int(qid)
        if q <= 0 or q in seen:
            continue
        seen.add(q)
        unique_ids.append(q)

    if not unique_ids:
        return [], {"inserted": 0, "updated": 0, "skipped": 0}

    rows = mysql_repo.fetch_questions_by_ids(unique_ids)
    row_by_id = {int(row["id"]): row for row in rows}
    options_by_qid = mysql_repo.fetch_options_for_questions(list(row_by_id.keys())) if row_by_id else {}

    canonical_by_id: dict[int, Any] = {}
    results: list[dict[str, Any]] = []
    for qid in unique_ids:
        row = row_by_id.get(qid)
        if row is None:
            results.append(
                {
                    "question_id": qid,
                    "status": "error",
                    "message": "question not found or inactive",
                    "type": None,
                }
            )
            continue
        canonical = canonicalize_question(question_row=row, option_rows=options_by_qid.get(qid, []))
        if int(canonical.qtype or 0) not in (1, 2):
            results.append(
                {
                    "question_id": qid,
                    "status": "error",
                    "message": f"unsupported question type: {canonical.qtype}",
                    "type": int(canonical.qtype or 0),
                }
            )
            continue
        canonical_by_id[qid] = canonical

    process_ids = [qid for qid in unique_ids if qid in canonical_by_id]
    if not process_ids:
        return results, {"inserted": 0, "updated": 0, "skipped": 0}

    canonicals = [canonical_by_id[qid] for qid in process_ids]
    stem_texts = [item.stem for item in canonicals]
    opts_texts = [item.options_block for item in canonicals]
    full_texts = [item.full_text for item in canonicals]
    stem_emb = embedder.encode(stem_texts)
    opts_emb = embedder.encode(opts_texts)
    full_emb = embedder.encode(full_texts)

    option_texts: list[str] = []
    option_meta: list[tuple[int, str, str]] = []
    for item in canonicals:
        for opt in item.option_items:
            option_texts.append(opt.answer)
            option_meta.append((item.question_id, opt.sl_no, opt.answer))
    option_emb = embedder.encode(option_texts) if option_texts else []

    option_records: list[OptionVectorRecord] = []
    option_vec_by_qid_sl: dict[tuple[int, str], Any] = {}
    for idx, (qid, sl_no, text) in enumerate(option_meta):
        vec = option_emb[idx]
        option_records.append(
            OptionVectorRecord(
                question_id=qid,
                sl_no=sl_no,
                option_text=text,
                option_vec=vec,
            )
        )
        option_vec_by_qid_sl[(qid, str(sl_no).upper())] = vec

    points: list[FaissPoint] = []
    correct_records: list[QuestionCorrectRecord] = []
    for idx, canonical in enumerate(canonicals):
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

        if canonical.qtype == 2:
            correct_records.append(
                QuestionCorrectRecord(
                    question_id=canonical.question_id,
                    qtype=canonical.qtype,
                    correct_letter=canonical.correct_letter or None,
                    correct_text=canonical.correct_text or None,
                    correct_vec=option_vec_by_qid_sl.get(
                        (canonical.question_id, str(canonical.correct_letter or "").upper())
                    ),
                    answer_key=None,
                )
            )
        else:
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

    faiss_rows = faiss_repo.upsert_points(points=points, allow_update=True)
    if option_records:
        faiss_repo.upsert_option_vectors(option_records)
    if correct_records:
        faiss_repo.upsert_question_correct(correct_records)

    qtype_by_id = {item.question_id: int(item.qtype) for item in canonicals}
    for qid in process_ids:
        results.append(
            {
                "question_id": qid,
                "status": "ok",
                "message": "upserted",
                "type": qtype_by_id.get(qid),
            }
        )
    return results, faiss_rows


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        faiss_stats = faiss_repo.stats()
        db_ok = mysql_repo.fetch_question_ids_chunk(after_id=0, limit=1) is not None
        lock_info = index_lock.read_info()
    except Exception as exc:
        logger.exception("Health check failed")
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "status": "ok",
        "mysql": "ok" if db_ok else "unknown",
        "embed_model": embedder.model_name,
        "faiss": faiss_stats,
        "lock": {"held": index_lock.is_locked(), "info": lock_info},
        "message": "Index is empty. Run build_index job." if int(faiss_stats.get("points", 0)) == 0 else "ready",
    }


@app.on_event("shutdown")
def shutdown_event() -> None:
    faiss_repo.close()
    mysql_repo.close()


@app.get("/v1/index/status")
def index_status() -> dict[str, Any]:
    stats = faiss_repo.stats()
    return {
        "status": "ok",
        "faiss": stats,
        "option_vector_questions": faiss_repo.count_option_vector_questions(),
        "question_correct_rows": faiss_repo.count_question_correct_rows(),
        "lock": {"held": index_lock.is_locked(), "info": index_lock.read_info()},
    }


@app.post("/v1/index/upsert")
def index_upsert(request: IndexUpsertRequest) -> dict[str, Any]:
    lock = _acquire_index_lock_or_423()
    try:
        results, faiss_rows = _upsert_questions([int(request.question_id)])
    finally:
        lock.release()

    row = results[0] if results else None
    if row is None:
        raise HTTPException(status_code=500, detail="upsert failed: no result produced")
    if row.get("status") != "ok":
        msg = str(row.get("message") or "upsert failed")
        if "not found" in msg:
            raise HTTPException(status_code=404, detail=msg)
        raise HTTPException(status_code=400, detail=msg)

    return {
        "status": "ok",
        "question_id": int(row["question_id"]),
        "type": row.get("type"),
        "faiss_rows": faiss_rows,
        "message": "upserted",
    }


@app.post("/v1/index/bulk_upsert")
def index_bulk_upsert(request: IndexBulkUpsertRequest) -> dict[str, Any]:
    ids = [int(x) for x in request.question_ids]
    lock = _acquire_index_lock_or_423()
    try:
        all_results: list[dict[str, Any]] = []
        agg = {"inserted": 0, "updated": 0, "skipped": 0}
        for i in range(0, len(ids), max(1, INDEX_UPSERT_BATCH_SIZE)):
            batch_ids = ids[i : i + max(1, INDEX_UPSERT_BATCH_SIZE)]
            batch_results, batch_rows = _upsert_questions(batch_ids)
            all_results.extend(batch_results)
            agg["inserted"] += int(batch_rows.get("inserted", 0))
            agg["updated"] += int(batch_rows.get("updated", 0))
            agg["skipped"] += int(batch_rows.get("skipped", 0))
    finally:
        lock.release()

    ok_count = sum(1 for item in all_results if item.get("status") == "ok")
    return {
        "status": "ok",
        "requested": len(ids),
        "ok": ok_count,
        "failed": len(ids) - ok_count,
        "faiss_rows": agg,
        "results": all_results,
    }


@app.post("/v1/similarity/search", response_model=list[SimilarityResult])
def similarity_search(request: SearchRequest) -> list[SimilarityResult]:
    total_points = faiss_repo.count_points()
    total_opt = faiss_repo.count_option_vector_questions()
    total_correct = faiss_repo.count_question_correct_rows()
    if total_opt < total_points or total_correct < total_points:
        logger.warning(
            (
                "Index metadata partially incomplete: question_index=%d option_vectors_q=%d question_correct=%d. "
                "Candidates without reranking metadata will be ignored."
            ),
            total_points,
            total_opt,
            total_correct,
        )

    query = _build_query_material(request)
    query_type = int(query["query_type"])
    query_stem_vec = query["stem_vec"]
    query_full_vec = query["full_vec"]
    query_option_items = list(query["option_items"])
    query_correct = dict(query["correct"])

    if query_type == 2 and query_correct.get("correct_vec") is None:
        raise HTTPException(status_code=400, detail="type=2 query requires resolvable correct option text")
    if query_type == 1 and not str(query_correct.get("answer_key") or "").strip():
        raise HTTPException(status_code=400, detail="type=1 query requires TF labels in options")

    shortlist_k = _build_shortlist_size(request.top_k)
    filters = request.filters.model_dump(exclude_none=True) if request.filters else {}
    filters["type"] = query_type
    hits = faiss_repo.search_full(
        query_vec=query_full_vec,
        top_k=shortlist_k,
        filters=filters,
        oversample_factor=1,
        exclude_ids={int(request.question_id)} if request.question_id is not None else None,
    )

    candidate_ids = [int(hit["question_id"]) for hit in hits]
    candidate_vectors = faiss_repo.get_vectors_by_ids(candidate_ids)
    candidate_correct = faiss_repo.get_question_correct_by_ids(candidate_ids)
    candidate_options = faiss_repo.get_option_vectors_by_ids(candidate_ids)

    query_tf_options = _attach_tf_labels(query_option_items, query_correct.get("answer_key")) if query_type == 1 else None

    results: list[SimilarityResult] = []
    for hit in hits:
        candidate_id = int(hit["question_id"])
        payload = hit.get("payload") or {}
        candidate_type = int(payload.get("type") or 0)
        if candidate_type != query_type:
            continue

        cand_vec = candidate_vectors.get(candidate_id, {})
        cand_stem_vec = cand_vec.get("stem")
        cand_corr = candidate_correct.get(candidate_id)
        cand_opts = candidate_options.get(candidate_id, [])
        if cand_stem_vec is None or cand_corr is None or not cand_opts:
            continue

        score_full = float(hit["score_full"])
        if query_type == 2:
            reranked = rerank_sba_candidate(
                score_full=score_full,
                query_stem_vec=query_stem_vec,
                query_correct_vec=query_correct.get("correct_vec"),
                query_option_items=query_option_items,
                query_correct_letter=query_correct.get("correct_letter"),
                cand_stem_vec=cand_stem_vec,
                cand_correct_vec=cand_corr.get("correct_vec"),
                cand_option_items=cand_opts,
                cand_correct_letter=cand_corr.get("correct_letter"),
                weight_stem=SBA_WEIGHT_STEM,
                weight_correct=SBA_WEIGHT_CORRECT,
                weight_opts=SBA_WEIGHT_OPTS,
                min_correct_score=SBA_MIN_CORRECT,
                min_stem_score=SBA_MIN_STEM,
            )
        else:
            cand_tf_options = _attach_tf_labels(cand_opts, cand_corr.get("answer_key"))
            reranked = rerank_tf_candidate(
                score_full=score_full,
                query_stem_vec=query_stem_vec,
                query_option_items=query_tf_options or [],
                cand_stem_vec=cand_stem_vec,
                cand_option_items=cand_tf_options,
                weight_stem=TF_WEIGHT_STEM,
                weight_opts=TF_WEIGHT_OPTS,
                weight_true=TF_WEIGHT_TRUE,
                weight_false=TF_WEIGHT_FALSE,
                min_opt_score=TF_MIN_OPT,
            )

        if reranked is None:
            continue
        if float(reranked["score_final"]) < float(request.min_score):
            continue

        options_from_payload = payload.get("options_lines")
        if not isinstance(options_from_payload, list):
            options_from_payload = [str(item.get("sl_no")) + ") " + str(item.get("option_text")) for item in cand_opts]

        results.append(
            SimilarityResult(
                query_type=query_type,
                question_id=candidate_id,
                type=candidate_type,
                score_full=float(reranked["score_full"]),
                score_stem=float(reranked["score_stem"]),
                score_opts=float(reranked["score_opts"]),
                score_ans=float(reranked["score_ans"]),
                score_t=(float(reranked["score_t"]) if "score_t" in reranked else None),
                score_f=(float(reranked["score_f"]) if "score_f" in reranked else None),
                score_final=float(reranked["score_final"]),
                pct_full=to_pct(reranked["score_full"]),
                pct_stem=to_pct(reranked["score_stem"]),
                pct_opts=to_pct(reranked["score_opts"]),
                pct_ans=to_pct(reranked["score_ans"]),
                pct_final=to_pct(reranked["score_final"]),
                subject_id=(int(payload["subject_id"]) if payload.get("subject_id") is not None else None),
                chapter_id=(int(payload["chapter_id"]) if payload.get("chapter_id") is not None else None),
                topic_id=(int(payload["topic_id"]) if payload.get("topic_id") is not None else None),
                snippet=SimilaritySnippet(
                    stem=str(payload.get("stem_text") or ""),
                    options=[str(item) for item in options_from_payload],
                    correct_text=(str(cand_corr.get("correct_text")) if cand_corr.get("correct_text") else None),
                    answer_key=(str(cand_corr.get("answer_key")) if cand_corr.get("answer_key") else None),
                ),
            )
        )

    results.sort(key=lambda item: item.score_final, reverse=True)
    return results[: request.top_k]
