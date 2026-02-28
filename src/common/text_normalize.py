from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any

from bs4 import BeautifulSoup


_WHITESPACE_RE = re.compile(r"\s+")
_OPTION_SPLIT_RE = re.compile(r"(?m)^\s*(?:[A-Ea-e]|[1-9])\s*[\)\.\:-]\s+")


@dataclass(frozen=True)
class CanonicalOption:
    sl_no: str
    answer: str
    correct_ans: str


@dataclass(frozen=True)
class CanonicalQuestion:
    question_id: int
    qtype: int
    subject_id: int | None
    chapter_id: int | None
    topic_id: int | None
    stem: str
    option_items: list[CanonicalOption]
    options_lines: list[str]
    options_block: str
    correct_letter: str
    correct_text: str
    answer_key: str
    full_text: str


def strip_html(text: str | None) -> str:
    if not text:
        return ""
    soup = BeautifulSoup(text, "html.parser")
    stripped = soup.get_text(" ", strip=True)
    return html.unescape(stripped)


def normalize_whitespace(text: str | None) -> str:
    if not text:
        return ""
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalize_text(text: str | None) -> str:
    return normalize_whitespace(strip_html(text))


def _sl_no_sort_key(value: str | None) -> tuple[int, Any]:
    if value is None:
        return (3, "")
    token = normalize_whitespace(str(value)).upper()
    if not token:
        return (3, "")
    if token.isdigit():
        return (0, int(token))
    if len(token) == 1 and "A" <= token <= "Z":
        return (1, ord(token))
    return (2, token)


def _extract_stem_from_question_and_answers(question_and_answers: str | None) -> str:
    if not question_and_answers:
        return ""
    soup = BeautifulSoup(question_and_answers, "html.parser")
    body = html.unescape(soup.get_text("\n", strip=True))
    if not body:
        return ""
    match = _OPTION_SPLIT_RE.search(body)
    if not match:
        return normalize_whitespace(body)
    stem = body[: match.start()].strip()
    return normalize_whitespace(stem or body)


def _canonical_options(option_rows: list[dict[str, Any]]) -> list[CanonicalOption]:
    ordered = sorted(option_rows, key=lambda row: _sl_no_sort_key(row.get("sl_no")))
    canonical: list[CanonicalOption] = []
    for idx, row in enumerate(ordered):
        label = normalize_whitespace(str(row.get("sl_no") or "")).upper()
        if not label:
            label = chr(ord("A") + idx)
        canonical.append(
            CanonicalOption(
                sl_no=label,
                answer=normalize_text(row.get("answer")),
                correct_ans=normalize_whitespace(str(row.get("correct_ans") or "")).upper(),
            )
        )
    return canonical


def canonicalize_question(question_row: dict[str, Any], option_rows: list[dict[str, Any]]) -> CanonicalQuestion:
    question_id = int(question_row["id"])
    qtype = int(question_row.get("type") or 0)
    stem = normalize_text(question_row.get("question_title"))
    if not stem:
        stem = _extract_stem_from_question_and_answers(question_row.get("question_and_answers"))

    options = _canonical_options(option_rows)
    options_lines = [f"{opt.sl_no}) {opt.answer}".strip() for opt in options]
    options_block = "\n".join(options_lines)

    correct_letter = ""
    correct_text = ""
    answer_key = ""

    if qtype == 2:
        for opt in options:
            if opt.correct_ans:
                correct_letter = opt.correct_ans[:1].upper()
                break
        option_map = {opt.sl_no.upper(): opt.answer for opt in options}
        correct_text = option_map.get(correct_letter, "")
        answer_hint = f"ANSWER={correct_text or correct_letter}"
    elif qtype == 1:
        answer_key = "".join(opt.correct_ans for opt in options if opt.correct_ans)
        answer_hint = f"ANSWER_KEY={answer_key}"
    else:
        answer_hint = ""

    full_text = (
        f"TYPE={qtype}\n"
        f"STEM={stem}\n"
        f"OPTIONS={options_block}\n"
        f"ANSWER_HINT={answer_hint}"
    )

    return CanonicalQuestion(
        question_id=question_id,
        qtype=qtype,
        subject_id=question_row.get("subject_id"),
        chapter_id=question_row.get("chapter_id"),
        topic_id=question_row.get("topic_id"),
        stem=stem,
        option_items=options,
        options_lines=options_lines,
        options_block=options_block,
        correct_letter=correct_letter,
        correct_text=correct_text,
        answer_key=answer_key,
        full_text=full_text,
    )
