from __future__ import annotations

from itertools import permutations
from typing import Any, Iterable, Sequence

import numpy as np


def cosine_similarity(a: Iterable[float] | None, b: Iterable[float] | None) -> float:
    if a is None or b is None:
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    if va.size == 0 or vb.size == 0:
        return 0.0
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def to_pct(value: float) -> float:
    return round(clamp01(value) * 100.0, 2)


def _as_vec_list(option_items: Sequence[dict[str, Any]]) -> tuple[list[str], list[np.ndarray], list[str]]:
    labels: list[str] = []
    vecs: list[np.ndarray] = []
    sl_nos: list[str] = []
    for item in option_items:
        vec = item.get("vec")
        if vec is None:
            continue
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            continue
        sl_nos.append(str(item.get("sl_no") or "").upper())
        labels.append(str(item.get("label") or "").upper())
        vecs.append(arr)
    return sl_nos, vecs, labels


def _matrix_cosine(query_vecs: list[np.ndarray], cand_vecs: list[np.ndarray]) -> np.ndarray:
    if not query_vecs or not cand_vecs:
        return np.zeros((0, 0), dtype=np.float32)
    q = np.vstack(query_vecs).astype(np.float32)
    c = np.vstack(cand_vecs).astype(np.float32)
    q_norms = np.linalg.norm(q, axis=1, keepdims=True)
    c_norms = np.linalg.norm(c, axis=1, keepdims=True)
    q_norms[q_norms == 0.0] = 1.0
    c_norms[c_norms == 0.0] = 1.0
    qn = q / q_norms
    cn = c / c_norms
    return qn @ cn.T


def best_permutation_score(query_option_items: Sequence[dict[str, Any]], cand_option_items: Sequence[dict[str, Any]]) -> float:
    _, query_vecs, _ = _as_vec_list(query_option_items)
    _, cand_vecs, _ = _as_vec_list(cand_option_items)
    q = len(query_vecs)
    c = len(cand_vecs)
    if q == 0 or c == 0:
        return 0.0

    matrix = _matrix_cosine(query_vecs, cand_vecs)
    best = -1.0

    if q <= c:
        for perm in permutations(range(c), q):
            score = float(np.mean([matrix[i, perm[i]] for i in range(q)]))
            if score > best:
                best = score
    else:
        for perm in permutations(range(q), c):
            score = float(np.mean([matrix[perm[j], j] for j in range(c)]))
            if score > best:
                best = score

    return clamp01(best if best >= 0.0 else 0.0)


def best_tf_permutation_score(
    query_option_items: Sequence[dict[str, Any]],
    cand_option_items: Sequence[dict[str, Any]],
) -> tuple[float, float]:
    _, query_vecs, query_labels = _as_vec_list(query_option_items)
    _, cand_vecs, cand_labels = _as_vec_list(cand_option_items)
    q = len(query_vecs)
    c = len(cand_vecs)
    if q == 0 or c == 0 or q != c:
        return -1.0, 0.0

    matrix = _matrix_cosine(query_vecs, cand_vecs)
    best_score = -1.0
    best_fraction = 0.0

    for perm in permutations(range(c), q):
        matched = 0
        valid = True
        for i in range(q):
            if query_labels[i] != cand_labels[perm[i]]:
                valid = False
                break
            matched += 1
        if not valid:
            continue
        score = float(np.mean([matrix[i, perm[i]] for i in range(q)]))
        if score > best_score:
            best_score = score
            best_fraction = matched / q

    if best_score < 0.0:
        return -1.0, 0.0
    return clamp01(best_score), clamp01(best_fraction)


def best_tf_true_false_scores(
    query_option_items: Sequence[dict[str, Any]],
    cand_option_items: Sequence[dict[str, Any]],
    weight_true: float,
    weight_false: float,
) -> dict[str, float] | None:
    _, query_vecs, query_labels = _as_vec_list(query_option_items)
    _, cand_vecs, cand_labels = _as_vec_list(cand_option_items)
    q = len(query_vecs)
    c = len(cand_vecs)
    if q == 0 or c == 0 or q != c:
        return None

    matrix = _matrix_cosine(query_vecs, cand_vecs)
    best_final_tf = -1.0
    best_score_t = 0.0
    best_score_f = 0.0
    best_label_agree = 0.0

    for perm in permutations(range(c), q):
        sims_t: list[float] = []
        sims_f: list[float] = []
        matched_same_label = 0
        valid = True
        for i in range(q):
            ql = query_labels[i]
            cl = cand_labels[perm[i]]
            if ql != cl:
                valid = False
                break
            matched_same_label += 1
            sim = float(matrix[i, perm[i]])
            if ql == "T":
                sims_t.append(sim)
            elif ql == "F":
                sims_f.append(sim)
            else:
                valid = False
                break
        if not valid:
            continue

        score_t = float(np.mean(sims_t)) if sims_t else 0.0
        score_f = float(np.mean(sims_f)) if sims_f else 0.0
        w_t = float(weight_true) if sims_t else 0.0
        w_f = float(weight_false) if sims_f else 0.0
        w_sum = w_t + w_f
        if w_sum <= 0.0:
            continue
        w_t /= w_sum
        w_f /= w_sum
        final_tf = (w_t * score_t) + (w_f * score_f)
        if final_tf > best_final_tf:
            best_final_tf = final_tf
            best_score_t = score_t
            best_score_f = score_f
            best_label_agree = matched_same_label / 5.0

    if best_final_tf < 0.0:
        return None
    return {
        "final_tf": clamp01(best_final_tf),
        "score_t": clamp01(best_score_t),
        "score_f": clamp01(best_score_f),
        "label_agreement": clamp01(best_label_agree),
    }


def rerank_sba_candidate(
    score_full: float,
    query_stem_vec: Iterable[float] | None,
    query_correct_vec: Iterable[float] | None,
    query_option_items: Sequence[dict[str, Any]],
    query_correct_letter: str | None,
    cand_stem_vec: Iterable[float] | None,
    cand_correct_vec: Iterable[float] | None,
    cand_option_items: Sequence[dict[str, Any]],
    cand_correct_letter: str | None,
    weight_stem: float,
    weight_correct: float,
    weight_opts: float,
    min_correct_score: float,
    min_stem_score: float,
    low_correct_penalty: float = 0.75,
) -> dict[str, float] | None:
    stem_score = cosine_similarity(query_stem_vec, cand_stem_vec)
    if stem_score < float(min_stem_score):
        return None

    correct_score = cosine_similarity(query_correct_vec, cand_correct_vec)

    q_letter = (query_correct_letter or "").strip().upper()
    c_letter = (cand_correct_letter or "").strip().upper()
    query_other = [item for item in query_option_items if str(item.get("sl_no") or "").upper() != q_letter]
    cand_other = [item for item in cand_option_items if str(item.get("sl_no") or "").upper() != c_letter]
    if not query_other or not cand_other:
        query_other = list(query_option_items)
        cand_other = list(cand_option_items)
    opts_score = best_permutation_score(query_other, cand_other)

    final_score = (
        float(weight_stem) * stem_score
        + float(weight_correct) * correct_score
        + float(weight_opts) * opts_score
    )
    if correct_score < float(min_correct_score):
        final_score = final_score * float(low_correct_penalty)

    return {
        "score_full": clamp01(score_full),
        "score_stem": clamp01(stem_score),
        "score_opts": clamp01(opts_score),
        "score_ans": clamp01(correct_score),
        "score_final": clamp01(final_score),
    }


def rerank_tf_candidate(
    score_full: float,
    query_stem_vec: Iterable[float] | None,
    query_option_items: Sequence[dict[str, Any]],
    cand_stem_vec: Iterable[float] | None,
    cand_option_items: Sequence[dict[str, Any]],
    weight_stem: float,
    weight_opts: float,
    weight_true: float,
    weight_false: float,
    min_opt_score: float,
) -> dict[str, float] | None:
    stem_score = cosine_similarity(query_stem_vec, cand_stem_vec)
    tf_scores = best_tf_true_false_scores(
        query_option_items=query_option_items,
        cand_option_items=cand_option_items,
        weight_true=weight_true,
        weight_false=weight_false,
    )
    if tf_scores is None:
        return None
    opts_score = float(tf_scores["final_tf"])
    if opts_score < float(min_opt_score):
        return None

    final_score = (float(weight_stem) * stem_score) + (float(weight_opts) * opts_score)
    return {
        "score_full": clamp01(score_full),
        "score_stem": clamp01(stem_score),
        "score_opts": clamp01(opts_score),
        "score_ans": clamp01(tf_scores["label_agreement"]),
        "score_t": clamp01(tf_scores["score_t"]),
        "score_f": clamp01(tf_scores["score_f"]),
        "score_final": clamp01(final_score),
    }


def compute_answer_score(
    query_type: int,
    query_correct_letter: str | None,
    query_answer_key: str | None,
    candidate_payload: dict[str, Any] | None,
) -> float:
    payload = candidate_payload or {}
    if query_type == 2:
        expected = (query_correct_letter or "").strip().upper()
        actual = str(payload.get("correct_letter") or "").strip().upper()
        if expected and actual and expected == actual:
            return 1.0
        return 0.0
    if query_type == 1:
        expected = (query_answer_key or "").strip().upper()
        actual = str(payload.get("answer_key") or "").strip().upper()
        if expected and actual and expected == actual:
            return 1.0
        return 0.0
    return 0.0


def compute_final_score(
    score_full: float,
    score_stem: float,
    score_opts: float,
    weight_full: float = 0.60,
    weight_stem: float = 0.25,
    weight_opts: float = 0.15,
) -> float:
    return float((weight_full * score_full) + (weight_stem * score_stem) + (weight_opts * score_opts))
