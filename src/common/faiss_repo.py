from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import faiss
import numpy as np


VECTOR_KINDS = ("full", "stem", "opts")


def _normalize_vector(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return arr / norm


def _normalize_matrix(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return arr / norms


def _sl_no_sort_value(sl_no: str | None) -> tuple[int, str]:
    token = str(sl_no or "").strip().upper()
    if len(token) == 1 and "A" <= token <= "Z":
        return (0, token)
    if token.isdigit():
        return (1, f"{int(token):06d}")
    return (2, token)


def _is_idmap_index(index: faiss.Index) -> bool:
    return "IndexIDMap" in index.__class__.__name__


@dataclass(frozen=True)
class FaissConfig:
    data_dir: Path
    index_type: str
    hnsw_m: int
    hnsw_ef_search: int
    search_multiplier: int

    @staticmethod
    def from_env() -> "FaissConfig":
        return FaissConfig(
            data_dir=Path(os.getenv("DATA_DIR", "data")),
            index_type=os.getenv("FAISS_INDEX_TYPE", "hnsw").strip().lower(),
            hnsw_m=int(os.getenv("FAISS_HNSW_M", "32")),
            hnsw_ef_search=int(os.getenv("FAISS_HNSW_EF_SEARCH", "128")),
            search_multiplier=max(1, int(os.getenv("FAISS_SEARCH_MULTIPLIER", "10"))),
        )


@dataclass(frozen=True)
class FaissPoint:
    question_id: int
    stem_vec: np.ndarray
    opts_vec: np.ndarray
    full_vec: np.ndarray
    payload: dict[str, Any]


@dataclass(frozen=True)
class OptionVectorRecord:
    question_id: int
    sl_no: str
    option_text: str
    option_vec: np.ndarray


@dataclass(frozen=True)
class QuestionCorrectRecord:
    question_id: int
    qtype: int
    correct_letter: str | None
    correct_text: str | None
    correct_vec: np.ndarray | None
    answer_key: str | None


class FaissRepo:
    def __init__(self, config: FaissConfig) -> None:
        self.config = config
        self.data_dir = config.data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_path = self.data_dir / "meta.sqlite"
        self._conn = sqlite3.connect(self.sqlite_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._init_db()

        self._indexes: dict[str, faiss.Index] = {}
        self.vector_size: int | None = None

    @staticmethod
    def from_env() -> "FaissRepo":
        return FaissRepo(FaissConfig.from_env())

    @property
    def _full_index_path(self) -> Path:
        return self.data_dir / "full.index"

    @property
    def _stem_index_path(self) -> Path:
        return self.data_dir / "stem.index"

    @property
    def _opts_index_path(self) -> Path:
        return self.data_dir / "opts.index"

    def close(self) -> None:
        self._conn.close()

    def _init_db(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS question_index (
                    question_id INTEGER PRIMARY KEY,
                    faiss_id INTEGER NOT NULL UNIQUE,
                    qtype INTEGER,
                    subject_id INTEGER,
                    chapter_id INTEGER,
                    topic_id INTEGER,
                    correct_letter TEXT,
                    answer_key TEXT,
                    correct_text TEXT,
                    stem_text TEXT,
                    options_lines_json TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS question_vectors (
                    question_id INTEGER PRIMARY KEY,
                    dim INTEGER NOT NULL,
                    stem_vec BLOB NOT NULL,
                    opts_vec BLOB NOT NULL,
                    full_vec BLOB NOT NULL,
                    FOREIGN KEY(question_id) REFERENCES question_index(question_id) ON DELETE CASCADE
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS option_vectors (
                    question_id INTEGER NOT NULL,
                    sl_no TEXT NOT NULL,
                    option_text TEXT NOT NULL,
                    option_vec BLOB NOT NULL,
                    PRIMARY KEY (question_id, sl_no),
                    FOREIGN KEY(question_id) REFERENCES question_index(question_id) ON DELETE CASCADE
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS question_correct (
                    question_id INTEGER PRIMARY KEY,
                    type INTEGER NOT NULL,
                    correct_letter TEXT NULL,
                    correct_text TEXT NULL,
                    correct_vec BLOB NULL,
                    answer_key TEXT NULL,
                    FOREIGN KEY(question_id) REFERENCES question_index(question_id) ON DELETE CASCADE
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS faiss_map (
                    vector_kind TEXT NOT NULL,
                    faiss_row_id INTEGER NOT NULL,
                    question_id INTEGER NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (vector_kind, faiss_row_id),
                    FOREIGN KEY(question_id) REFERENCES question_index(question_id) ON DELETE CASCADE
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS faiss_active (
                    question_id INTEGER NOT NULL,
                    vector_kind TEXT NOT NULL,
                    faiss_row_id INTEGER NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (question_id, vector_kind),
                    UNIQUE (vector_kind, faiss_row_id),
                    FOREIGN KEY(question_id) REFERENCES question_index(question_id) ON DELETE CASCADE
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_question_index_subject ON question_index(subject_id)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_question_index_chapter ON question_index(chapter_id)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_question_index_topic ON question_index(topic_id)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_option_vectors_qid ON option_vectors(question_id)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_question_correct_type ON question_correct(type)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_faiss_map_qid_kind_active ON faiss_map(question_id, vector_kind, is_active)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_faiss_active_kind_qid ON faiss_active(vector_kind, question_id)"
            )

    def _set_meta(self, key: str, value: str) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO meta(key, value) VALUES(?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value
                """,
                (key, str(value)),
            )

    def _get_meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return str(row["value"]) if row else None

    def _all_index_paths(self) -> list[Path]:
        return [self._full_index_path, self._stem_index_path, self._opts_index_path]

    def _create_base_index(self, dim: int) -> faiss.Index:
        if self.config.index_type == "flat":
            base = faiss.IndexFlatIP(dim)
        elif self.config.index_type == "hnsw":
            base = faiss.IndexHNSWFlat(dim, self.config.hnsw_m, faiss.METRIC_INNER_PRODUCT)
            base.hnsw.efSearch = self.config.hnsw_ef_search
        else:
            raise ValueError("FAISS_INDEX_TYPE must be 'flat' or 'hnsw'")
        return base

    def _apply_hnsw_runtime_params(self, index: faiss.Index) -> None:
        if self.config.index_type != "hnsw":
            return
        if hasattr(index, "hnsw"):
            index.hnsw.efSearch = self.config.hnsw_ef_search

    def _read_index_dim_if_exists(self) -> int | None:
        if not self._full_index_path.exists():
            return None
        index = faiss.read_index(str(self._full_index_path))
        return int(index.d)

    def _ensure_vector_size(self) -> int:
        if self.vector_size is not None:
            return int(self.vector_size)
        raw = self._get_meta("vector_size")
        if raw is None:
            raise RuntimeError("vector_size is not initialized")
        self.vector_size = int(raw)
        return int(self.vector_size)

    def ensure_indexes(self, vector_size: int | None, rebuild: bool = False) -> None:
        if rebuild and not vector_size:
            raise ValueError("vector_size is required when rebuild=True")

        if vector_size is None:
            meta_dim = self._get_meta("vector_size")
            if meta_dim:
                vector_size = int(meta_dim)
            else:
                vector_size = self._read_index_dim_if_exists()

        if vector_size is None:
            raise RuntimeError("FAISS indexes are not initialized. Run build_index first, or provide vector_size.")

        self.vector_size = int(vector_size)

        if rebuild:
            self.reset_storage(vector_size=self.vector_size)
            return

        missing_paths = [path for path in self._all_index_paths() if not path.exists()]
        if missing_paths:
            self._indexes = {
                "full": self._create_base_index(self.vector_size),
                "stem": self._create_base_index(self.vector_size),
                "opts": self._create_base_index(self.vector_size),
            }
            self._save_indexes()
        else:
            self._indexes = {
                "full": faiss.read_index(str(self._full_index_path)),
                "stem": faiss.read_index(str(self._stem_index_path)),
                "opts": faiss.read_index(str(self._opts_index_path)),
            }
            for idx in self._indexes.values():
                self._apply_hnsw_runtime_params(idx)

        self._set_meta("vector_size", str(self.vector_size))
        self._set_meta("index_type", self.config.index_type)
        self._validate_or_rebuild_if_needed()

    def _validate_or_rebuild_if_needed(self) -> None:
        if not self._indexes:
            return

        db_count = self.count_points()
        index_counts = [int(self._indexes[name].ntotal) for name in VECTOR_KINDS]
        dims = [int(self._indexes[name].d) for name in VECTOR_KINDS]
        if any(dim != self.vector_size for dim in dims):
            raise RuntimeError(f"FAISS index dimension mismatch. expected={self.vector_size}, actual={dims}")

        if any(_is_idmap_index(self._indexes[name]) for name in VECTOR_KINDS):
            self._rebuild_indexes_from_sqlite()
            return

        if len(set(index_counts)) != 1:
            self._rebuild_indexes_from_sqlite()
            return

        active_counts = {kind: self.count_active(kind) for kind in VECTOR_KINDS}
        if any(active_counts[kind] != db_count for kind in VECTOR_KINDS):
            self._rebuild_indexes_from_sqlite()
            return

        for kind in VECTOR_KINDS:
            row = self._conn.execute(
                "SELECT MAX(faiss_row_id) AS max_row FROM faiss_active WHERE vector_kind = ?",
                (kind,),
            ).fetchone()
            max_row = None if row is None else row["max_row"]
            if max_row is not None and int(max_row) >= int(self._indexes[kind].ntotal):
                self._rebuild_indexes_from_sqlite()
                return

    def reset_storage(self, vector_size: int) -> None:
        self.vector_size = int(vector_size)
        with self._conn:
            self._conn.execute("DELETE FROM faiss_active")
            self._conn.execute("DELETE FROM faiss_map")
            self._conn.execute("DELETE FROM option_vectors")
            self._conn.execute("DELETE FROM question_correct")
            self._conn.execute("DELETE FROM question_vectors")
            self._conn.execute("DELETE FROM question_index")
            self._conn.execute("DELETE FROM meta")

        self._indexes = {
            "full": self._create_base_index(self.vector_size),
            "stem": self._create_base_index(self.vector_size),
            "opts": self._create_base_index(self.vector_size),
        }
        self._set_meta("vector_size", str(self.vector_size))
        self._set_meta("index_type", self.config.index_type)
        self._save_indexes()

    def _save_indexes(self) -> None:
        if not self._indexes:
            return
        faiss.write_index(self._indexes["full"], str(self._full_index_path))
        faiss.write_index(self._indexes["stem"], str(self._stem_index_path))
        faiss.write_index(self._indexes["opts"], str(self._opts_index_path))

    def _append_rows(self, kind: str, matrix: np.ndarray) -> list[int]:
        if matrix.size == 0:
            return []
        index = self._indexes[kind]
        start = int(index.ntotal)
        index.add(matrix)
        return list(range(start, start + int(matrix.shape[0])))

    def _mark_active_rows(self, kind: str, question_ids: list[int], row_ids: list[int]) -> None:
        if not question_ids:
            return
        placeholders = ",".join(["?"] * len(question_ids))
        old_rows = self._conn.execute(
            f"""
            SELECT question_id, faiss_row_id
            FROM faiss_active
            WHERE vector_kind = ? AND question_id IN ({placeholders})
            """,
            (kind, *question_ids),
        ).fetchall()
        old_by_qid = {int(row["question_id"]): int(row["faiss_row_id"]) for row in old_rows}

        self._conn.executemany(
            """
            INSERT INTO faiss_map(vector_kind, faiss_row_id, question_id, is_active)
            VALUES(?, ?, ?, 1)
            ON CONFLICT(vector_kind, faiss_row_id) DO UPDATE SET
              question_id = excluded.question_id,
              is_active = 1
            """,
            [(kind, int(row_id), int(qid)) for qid, row_id in zip(question_ids, row_ids, strict=False)],
        )

        stale: list[tuple[str, int]] = []
        for qid, row_id in zip(question_ids, row_ids, strict=False):
            old = old_by_qid.get(int(qid))
            if old is not None and int(old) != int(row_id):
                stale.append((kind, int(old)))
        if stale:
            self._conn.executemany(
                """
                UPDATE faiss_map
                SET is_active = 0
                WHERE vector_kind = ? AND faiss_row_id = ?
                """,
                stale,
            )

        self._conn.executemany(
            """
            INSERT INTO faiss_active(question_id, vector_kind, faiss_row_id)
            VALUES(?, ?, ?)
            ON CONFLICT(question_id, vector_kind) DO UPDATE SET
              faiss_row_id = excluded.faiss_row_id,
              updated_at = CURRENT_TIMESTAMP
            """,
            [(int(qid), kind, int(row_id)) for qid, row_id in zip(question_ids, row_ids, strict=False)],
        )

    def _rebuild_indexes_from_sqlite(self, chunk_size: int = 5000) -> None:
        if self.vector_size is None:
            raise RuntimeError("vector_size is not initialized")

        self._indexes = {
            "full": self._create_base_index(self.vector_size),
            "stem": self._create_base_index(self.vector_size),
            "opts": self._create_base_index(self.vector_size),
        }
        with self._conn:
            self._conn.execute("DELETE FROM faiss_active")
            self._conn.execute("DELETE FROM faiss_map")

        offset = 0
        while True:
            rows = self._conn.execute(
                """
                SELECT question_id, dim, stem_vec, opts_vec, full_vec
                FROM question_vectors
                ORDER BY question_id
                LIMIT ? OFFSET ?
                """,
                (chunk_size, offset),
            ).fetchall()
            if not rows:
                break

            qids: list[int] = []
            stem_vectors: list[np.ndarray] = []
            opts_vectors: list[np.ndarray] = []
            full_vectors: list[np.ndarray] = []
            for row in rows:
                dim = int(row["dim"])
                if dim != self.vector_size:
                    raise RuntimeError(
                        f"Stored vector dimension mismatch in SQLite. expected={self.vector_size}, got={dim}"
                    )
                qids.append(int(row["question_id"]))
                stem_vectors.append(np.frombuffer(row["stem_vec"], dtype=np.float32, count=self.vector_size))
                opts_vectors.append(np.frombuffer(row["opts_vec"], dtype=np.float32, count=self.vector_size))
                full_vectors.append(np.frombuffer(row["full_vec"], dtype=np.float32, count=self.vector_size))

            stem_rows = self._append_rows("stem", _normalize_matrix(np.vstack(stem_vectors)))
            opts_rows = self._append_rows("opts", _normalize_matrix(np.vstack(opts_vectors)))
            full_rows = self._append_rows("full", _normalize_matrix(np.vstack(full_vectors)))

            with self._conn:
                self._mark_active_rows("stem", qids, stem_rows)
                self._mark_active_rows("opts", qids, opts_rows)
                self._mark_active_rows("full", qids, full_rows)
                self._conn.executemany(
                    """
                    UPDATE question_index
                    SET faiss_id = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE question_id = ?
                    """,
                    [(int(row_id), int(qid)) for qid, row_id in zip(qids, full_rows, strict=False)],
                )

            offset += len(rows)

        self._save_indexes()

    def count_points(self) -> int:
        row = self._conn.execute("SELECT COUNT(1) AS cnt FROM question_index").fetchone()
        return int(row["cnt"]) if row else 0

    def count_active(self, kind: str = "full") -> int:
        row = self._conn.execute(
            "SELECT COUNT(1) AS cnt FROM faiss_active WHERE vector_kind = ?",
            (str(kind),),
        ).fetchone()
        return int(row["cnt"]) if row else 0

    def count_option_vector_questions(self) -> int:
        row = self._conn.execute("SELECT COUNT(DISTINCT question_id) AS cnt FROM option_vectors").fetchone()
        return int(row["cnt"]) if row else 0

    def count_question_correct_rows(self) -> int:
        row = self._conn.execute("SELECT COUNT(1) AS cnt FROM question_correct").fetchone()
        return int(row["cnt"]) if row else 0

    def index_exists(self) -> bool:
        return all(path.exists() for path in self._all_index_paths())

    def fetch_question_ids_chunk(self, after_id: int, limit: int) -> list[int]:
        rows = self._conn.execute(
            """
            SELECT question_id
            FROM question_index
            WHERE question_id > ?
            ORDER BY question_id
            LIMIT ?
            """,
            (int(after_id), int(limit)),
        ).fetchall()
        return [int(row["question_id"]) for row in rows]

    def get_existing_question_ids(self, question_ids: list[int]) -> set[int]:
        if not question_ids:
            return set()
        placeholders = ",".join(["?"] * len(question_ids))
        rows = self._conn.execute(
            f"SELECT question_id FROM question_index WHERE question_id IN ({placeholders})",
            tuple(question_ids),
        ).fetchall()
        return {int(row["question_id"]) for row in rows}

    def get_question_ids_with_option_vectors(self, question_ids: list[int]) -> set[int]:
        if not question_ids:
            return set()
        placeholders = ",".join(["?"] * len(question_ids))
        rows = self._conn.execute(
            f"SELECT DISTINCT question_id FROM option_vectors WHERE question_id IN ({placeholders})",
            tuple(question_ids),
        ).fetchall()
        return {int(row["question_id"]) for row in rows}

    def get_question_ids_with_question_correct(self, question_ids: list[int]) -> set[int]:
        if not question_ids:
            return set()
        placeholders = ",".join(["?"] * len(question_ids))
        rows = self._conn.execute(
            f"SELECT question_id FROM question_correct WHERE question_id IN ({placeholders})",
            tuple(question_ids),
        ).fetchall()
        return {int(row["question_id"]) for row in rows}

    def upsert_points(self, points: list[FaissPoint], allow_update: bool = False) -> dict[str, int]:
        if not points:
            return {"inserted": 0, "updated": 0, "skipped": 0}
        if self.vector_size is None:
            self.ensure_indexes(vector_size=int(points[0].full_vec.shape[0]))
        assert self.vector_size is not None

        for point in points:
            for key, vec in (("full_vec", point.full_vec), ("stem_vec", point.stem_vec), ("opts_vec", point.opts_vec)):
                if int(vec.shape[0]) != self.vector_size:
                    raise ValueError(
                        f"{key} dimension mismatch for question_id={point.question_id}. "
                        f"expected={self.vector_size}, got={int(vec.shape[0])}"
                    )

        incoming_ids = [int(point.question_id) for point in points]
        existing_ids = self.get_existing_question_ids(incoming_ids)
        if allow_update:
            to_process = list(points)
            inserted = sum(1 for point in points if int(point.question_id) not in existing_ids)
            updated = len(points) - inserted
            skipped = 0
        else:
            to_process = [point for point in points if int(point.question_id) not in existing_ids]
            inserted = len(to_process)
            updated = 0
            skipped = len(points) - inserted
            if not to_process:
                return {"inserted": 0, "updated": 0, "skipped": skipped}

        qids = [int(point.question_id) for point in to_process]
        stem_mat = _normalize_matrix(np.vstack([point.stem_vec for point in to_process]))
        opts_mat = _normalize_matrix(np.vstack([point.opts_vec for point in to_process]))
        full_mat = _normalize_matrix(np.vstack([point.full_vec for point in to_process]))

        stem_rows = self._append_rows("stem", stem_mat)
        opts_rows = self._append_rows("opts", opts_mat)
        full_rows = self._append_rows("full", full_mat)
        self._save_indexes()

        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO question_index(
                    question_id, faiss_id, qtype, subject_id, chapter_id, topic_id,
                    correct_letter, answer_key, correct_text, stem_text, options_lines_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(question_id) DO UPDATE SET
                    faiss_id = excluded.faiss_id,
                    qtype = excluded.qtype,
                    subject_id = excluded.subject_id,
                    chapter_id = excluded.chapter_id,
                    topic_id = excluded.topic_id,
                    correct_letter = excluded.correct_letter,
                    answer_key = excluded.answer_key,
                    correct_text = excluded.correct_text,
                    stem_text = excluded.stem_text,
                    options_lines_json = excluded.options_lines_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                [
                    (
                        int(point.question_id),
                        int(full_rows[idx]),
                        point.payload.get("type"),
                        point.payload.get("subject_id"),
                        point.payload.get("chapter_id"),
                        point.payload.get("topic_id"),
                        point.payload.get("correct_letter"),
                        point.payload.get("answer_key"),
                        point.payload.get("correct_text"),
                        point.payload.get("stem_text"),
                        json.dumps(point.payload.get("options_lines") or [], ensure_ascii=False),
                    )
                    for idx, point in enumerate(to_process)
                ],
            )
            self._conn.executemany(
                """
                INSERT INTO question_vectors(question_id, dim, stem_vec, opts_vec, full_vec)
                VALUES(?, ?, ?, ?, ?)
                ON CONFLICT(question_id) DO UPDATE SET
                    dim = excluded.dim,
                    stem_vec = excluded.stem_vec,
                    opts_vec = excluded.opts_vec,
                    full_vec = excluded.full_vec
                """,
                [
                    (
                        int(point.question_id),
                        int(self.vector_size),
                        _normalize_vector(point.stem_vec).astype(np.float32).tobytes(),
                        _normalize_vector(point.opts_vec).astype(np.float32).tobytes(),
                        _normalize_vector(point.full_vec).astype(np.float32).tobytes(),
                    )
                    for point in to_process
                ],
            )
            self._mark_active_rows("stem", qids, stem_rows)
            self._mark_active_rows("opts", qids, opts_rows)
            self._mark_active_rows("full", qids, full_rows)

        return {"inserted": inserted, "updated": updated, "skipped": skipped}

    def upsert_option_vectors(self, rows: list[OptionVectorRecord]) -> None:
        if not rows:
            return
        dim = self._ensure_vector_size()
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO option_vectors(question_id, sl_no, option_text, option_vec)
                VALUES(?, ?, ?, ?)
                ON CONFLICT(question_id, sl_no) DO UPDATE SET
                    option_text = excluded.option_text,
                    option_vec = excluded.option_vec
                """,
                [
                    (
                        int(row.question_id),
                        str(row.sl_no).upper(),
                        str(row.option_text or ""),
                        _normalize_vector(np.asarray(row.option_vec, dtype=np.float32))
                        .astype(np.float32)
                        .reshape(dim)
                        .tobytes(),
                    )
                    for row in rows
                ],
            )

    def upsert_question_correct(self, rows: list[QuestionCorrectRecord]) -> None:
        if not rows:
            return
        dim = self._ensure_vector_size()
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO question_correct(question_id, type, correct_letter, correct_text, correct_vec, answer_key)
                VALUES(?, ?, ?, ?, ?, ?)
                ON CONFLICT(question_id) DO UPDATE SET
                    type = excluded.type,
                    correct_letter = excluded.correct_letter,
                    correct_text = excluded.correct_text,
                    correct_vec = excluded.correct_vec,
                    answer_key = excluded.answer_key
                """,
                [
                    (
                        int(row.question_id),
                        int(row.qtype),
                        (str(row.correct_letter).upper() if row.correct_letter else None),
                        (str(row.correct_text) if row.correct_text else None),
                        (
                            _normalize_vector(np.asarray(row.correct_vec, dtype=np.float32))
                            .astype(np.float32)
                            .reshape(dim)
                            .tobytes()
                            if row.correct_vec is not None
                            else None
                        ),
                        (str(row.answer_key).upper() if row.answer_key else None),
                    )
                    for row in rows
                ],
            )

    def _row_to_payload(self, row: sqlite3.Row) -> dict[str, Any]:
        try:
            options_lines = json.loads(row["options_lines_json"] or "[]")
            if not isinstance(options_lines, list):
                options_lines = []
        except Exception:
            options_lines = []

        return {
            "question_id": int(row["question_id"]),
            "type": row["qtype"],
            "subject_id": row["subject_id"],
            "chapter_id": row["chapter_id"],
            "topic_id": row["topic_id"],
            "correct_letter": row["correct_letter"],
            "answer_key": row["answer_key"],
            "correct_text": row["correct_text"],
            "stem_text": row["stem_text"],
            "options_lines": options_lines,
        }

    def get_payloads_by_ids(self, question_ids: list[int]) -> dict[int, dict[str, Any]]:
        if not question_ids:
            return {}
        placeholders = ",".join(["?"] * len(question_ids))
        rows = self._conn.execute(
            f"""
            SELECT question_id, qtype, subject_id, chapter_id, topic_id, correct_letter,
                   answer_key, correct_text, stem_text, options_lines_json
            FROM question_index
            WHERE question_id IN ({placeholders})
            """,
            tuple(question_ids),
        ).fetchall()
        return {int(row["question_id"]): self._row_to_payload(row) for row in rows}

    def get_payload(self, question_id: int) -> dict[str, Any] | None:
        rows = self.get_payloads_by_ids([question_id])
        return rows.get(int(question_id))

    def get_vectors_by_ids(self, question_ids: list[int]) -> dict[int, dict[str, np.ndarray]]:
        if not question_ids:
            return {}
        dim = self._ensure_vector_size()
        placeholders = ",".join(["?"] * len(question_ids))
        rows = self._conn.execute(
            f"""
            SELECT question_id, dim, stem_vec, opts_vec, full_vec
            FROM question_vectors
            WHERE question_id IN ({placeholders})
            """,
            tuple(question_ids),
        ).fetchall()
        result: dict[int, dict[str, np.ndarray]] = {}
        for row in rows:
            row_dim = int(row["dim"])
            if row_dim != dim:
                continue
            qid = int(row["question_id"])
            result[qid] = {
                "stem": np.frombuffer(row["stem_vec"], dtype=np.float32, count=row_dim),
                "opts": np.frombuffer(row["opts_vec"], dtype=np.float32, count=row_dim),
                "full": np.frombuffer(row["full_vec"], dtype=np.float32, count=row_dim),
            }
        return result

    def get_option_vectors_by_ids(self, question_ids: list[int]) -> dict[int, list[dict[str, Any]]]:
        if not question_ids:
            return {}
        dim = self._ensure_vector_size()
        placeholders = ",".join(["?"] * len(question_ids))
        rows = self._conn.execute(
            f"""
            SELECT question_id, sl_no, option_text, option_vec
            FROM option_vectors
            WHERE question_id IN ({placeholders})
            ORDER BY question_id, sl_no
            """,
            tuple(question_ids),
        ).fetchall()
        grouped: dict[int, list[dict[str, Any]]] = {}
        for row in rows:
            qid = int(row["question_id"])
            grouped.setdefault(qid, []).append(
                {
                    "sl_no": str(row["sl_no"]).upper(),
                    "option_text": str(row["option_text"] or ""),
                    "vec": np.frombuffer(row["option_vec"], dtype=np.float32, count=dim),
                }
            )
        for qid, items in grouped.items():
            grouped[qid] = sorted(items, key=lambda x: _sl_no_sort_value(x["sl_no"]))
        return grouped

    def get_option_vectors(self, question_id: int) -> list[dict[str, Any]]:
        return self.get_option_vectors_by_ids([question_id]).get(int(question_id), [])

    def get_question_correct_by_ids(self, question_ids: list[int]) -> dict[int, dict[str, Any]]:
        if not question_ids:
            return {}
        dim = self._ensure_vector_size()
        placeholders = ",".join(["?"] * len(question_ids))
        rows = self._conn.execute(
            f"""
            SELECT question_id, type, correct_letter, correct_text, correct_vec, answer_key
            FROM question_correct
            WHERE question_id IN ({placeholders})
            """,
            tuple(question_ids),
        ).fetchall()
        result: dict[int, dict[str, Any]] = {}
        for row in rows:
            qid = int(row["question_id"])
            correct_vec = row["correct_vec"]
            result[qid] = {
                "question_id": qid,
                "type": int(row["type"]),
                "correct_letter": row["correct_letter"],
                "correct_text": row["correct_text"],
                "correct_vec": (
                    np.frombuffer(correct_vec, dtype=np.float32, count=dim) if correct_vec is not None else None
                ),
                "answer_key": row["answer_key"],
            }
        return result

    def get_question_correct(self, question_id: int) -> dict[str, Any] | None:
        return self.get_question_correct_by_ids([question_id]).get(int(question_id))

    def get_point(self, question_id: int, with_vectors: bool = False) -> dict[str, Any] | None:
        payload = self.get_payload(question_id)
        if payload is None:
            return None
        data: dict[str, Any] = {"question_id": int(question_id), "payload": payload}
        if with_vectors:
            vectors = self.get_vectors_by_ids([question_id]).get(int(question_id))
            if vectors is None:
                return None
            data["vectors"] = vectors
        return data

    @staticmethod
    def _matches_filters(payload: dict[str, Any], filters: dict[str, Any] | None) -> bool:
        if not filters:
            return True
        for key in ("subject_id", "chapter_id", "topic_id", "type"):
            expected = filters.get(key)
            if expected is None:
                continue
            if payload.get(key) != expected:
                return False
        return True

    def _map_active_full_rows(self, row_ids: list[int]) -> dict[int, int]:
        if not row_ids:
            return {}
        placeholders = ",".join(["?"] * len(row_ids))
        rows = self._conn.execute(
            f"""
            SELECT faiss_row_id, question_id
            FROM faiss_active
            WHERE vector_kind = 'full'
              AND faiss_row_id IN ({placeholders})
            """,
            tuple(row_ids),
        ).fetchall()
        return {int(row["faiss_row_id"]): int(row["question_id"]) for row in rows}

    def search_full(
        self,
        query_vec: Iterable[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
        oversample_factor: int | None = None,
        exclude_ids: set[int] | None = None,
    ) -> list[dict[str, Any]]:
        if not self._indexes:
            raise RuntimeError("FAISS indexes are not initialized")
        if top_k <= 0 or self._indexes["full"].ntotal == 0:
            return []

        query = _normalize_vector(np.asarray(list(query_vec), dtype=np.float32))
        limit = max(top_k, 1)
        excluded = exclude_ids or set()
        seen_qids: set[int] = set()
        results: list[dict[str, Any]] = []

        ntotal = int(self._indexes["full"].ntotal)
        mult = oversample_factor or self.config.search_multiplier
        search_k = min(ntotal, max(limit * max(1, mult), limit))

        while True:
            scores, ids = self._indexes["full"].search(query.reshape(1, -1), search_k)
            candidate_rows = [int(idx) for idx in ids[0] if int(idx) >= 0]
            row_to_qid = self._map_active_full_rows(candidate_rows)
            payload_by_id = self.get_payloads_by_ids(list(set(row_to_qid.values())))

            for row_id, score in zip(ids[0], scores[0], strict=False):
                rid = int(row_id)
                if rid < 0:
                    continue
                qid = row_to_qid.get(rid)
                if qid is None or qid in excluded or qid in seen_qids:
                    continue
                payload = payload_by_id.get(qid)
                if payload is None:
                    continue
                if not self._matches_filters(payload, filters):
                    continue
                results.append({"question_id": qid, "score_full": float(score), "payload": payload})
                seen_qids.add(qid)
                if len(results) >= limit:
                    return results

            if search_k >= ntotal:
                break
            expanded = min(ntotal, max(search_k * 2, limit))
            if expanded == search_k:
                break
            search_k = expanded

        return results

    def last_updated_at(self) -> str | None:
        row = self._conn.execute(
            """
            SELECT MAX(updated_at) AS ts
            FROM (
                SELECT MAX(updated_at) AS updated_at FROM question_index
                UNION ALL
                SELECT MAX(updated_at) AS updated_at FROM faiss_active
            )
            """,
        ).fetchone()
        if row and row["ts"]:
            return str(row["ts"])
        return None

    def stats(self) -> dict[str, Any]:
        vector_size = self.vector_size
        if vector_size is None:
            raw = self._get_meta("vector_size")
            if raw:
                vector_size = int(raw)
        full_ntotal = int(self._indexes["full"].ntotal) if self._indexes.get("full") else 0
        return {
            "index_exists": self.index_exists(),
            "data_dir": str(self.data_dir),
            "index_type": self.config.index_type,
            "vector_size": vector_size,
            "points": self.count_points(),
            "faiss_full_rows": full_ntotal,
            "active_questions": self.count_active("full"),
            "last_updated_at": self.last_updated_at(),
        }
