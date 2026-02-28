from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import pymysql
from pymysql.cursors import DictCursor


@dataclass(frozen=True)
class MySQLConfig:
    host: str
    port: int
    database: str
    user: str
    password: str

    @staticmethod
    def from_env() -> "MySQLConfig":
        return MySQLConfig(
            host=os.getenv("MYSQL_HOST", "127.0.0.1"),
            port=int(os.getenv("MYSQL_PORT", "3306")),
            database=os.getenv("MYSQL_DB", ""),
            user=os.getenv("MYSQL_USER", ""),
            password=os.getenv("MYSQL_PASS", ""),
        )


class MySQLRepo:
    def __init__(self, config: MySQLConfig) -> None:
        self.config = config
        self._conn: pymysql.connections.Connection | None = None

    def _connect(self) -> pymysql.connections.Connection:
        return pymysql.connect(
            host=self.config.host,
            port=self.config.port,
            user=self.config.user,
            password=self.config.password,
            database=self.config.database,
            charset="utf8mb4",
            autocommit=False,
            cursorclass=DictCursor,
        )

    def _get_conn(self) -> pymysql.connections.Connection:
        if self._conn is None:
            self._conn = self._connect()
        else:
            self._conn.ping(reconnect=True)
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def fetch_questions_chunk(self, after_id: int, limit: int) -> list[dict[str, Any]]:
        sql = """
            SELECT
              id,
              type,
              question_title,
              question_and_answers,
              correct_ans,
              subject_id,
              chapter_id,
              topic_id
            FROM questions
            WHERE id > %s
              AND deleted_at IS NULL
              AND COALESCE(disable, 0) = 0
            ORDER BY id
            LIMIT %s
        """
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(sql, (after_id, limit))
            return list(cur.fetchall())

    def fetch_question_ids_chunk(self, after_id: int, limit: int) -> list[int]:
        sql = """
            SELECT id
            FROM questions
            WHERE id > %s
              AND deleted_at IS NULL
              AND COALESCE(disable, 0) = 0
            ORDER BY id
            LIMIT %s
        """
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(sql, (after_id, limit))
            rows = cur.fetchall()
        return [int(row["id"]) for row in rows]

    def fetch_question_by_id(self, question_id: int) -> dict[str, Any] | None:
        sql = """
            SELECT
              id,
              type,
              question_title,
              question_and_answers,
              correct_ans,
              disable,
              deleted_at,
              subject_id,
              chapter_id,
              topic_id
            FROM questions
            WHERE id = %s
            LIMIT 1
        """
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(sql, (question_id,))
            row = cur.fetchone()
        return row

    def fetch_questions_by_ids(self, question_ids: list[int]) -> list[dict[str, Any]]:
        if not question_ids:
            return []
        placeholders = ",".join(["%s"] * len(question_ids))
        sql = f"""
            SELECT
              id,
              type,
              question_title,
              question_and_answers,
              correct_ans,
              disable,
              deleted_at,
              subject_id,
              chapter_id,
              topic_id
            FROM questions
            WHERE id IN ({placeholders})
              AND deleted_at IS NULL
              AND COALESCE(disable, 0) = 0
            ORDER BY id
        """
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(sql, tuple(question_ids))
            return list(cur.fetchall())

    def fetch_options_for_questions(self, question_ids: list[int]) -> dict[int, list[dict[str, Any]]]:
        if not question_ids:
            return {}
        placeholders = ",".join(["%s"] * len(question_ids))
        sql = f"""
            SELECT
              question_id,
              answer,
              sl_no,
              correct_ans
            FROM question_ans
            WHERE question_id IN ({placeholders})
            ORDER BY question_id, sl_no
        """
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(sql, tuple(question_ids))
            rows = list(cur.fetchall())

        grouped: dict[int, list[dict[str, Any]]] = {}
        for row in rows:
            qid = int(row["question_id"])
            grouped.setdefault(qid, []).append(row)
        return grouped

    def fetch_options_for_question(self, question_id: int) -> list[dict[str, Any]]:
        grouped = self.fetch_options_for_questions([question_id])
        return grouped.get(question_id, [])

    def replace_question_similarities(self, question_id: int, similarities: list[dict[str, Any]]) -> None:
        conn = self._get_conn()
        delete_sql = "DELETE FROM question_similarities WHERE question_id = %s"
        insert_sql = """
            INSERT INTO question_similarities (
              question_id,
              similar_question_id,
              score_final,
              score_full,
              score_stem,
              score_opts,
              score_ans
            ) VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
              score_final = VALUES(score_final),
              score_full = VALUES(score_full),
              score_stem = VALUES(score_stem),
              score_opts = VALUES(score_opts),
              score_ans = VALUES(score_ans),
              created_at = CURRENT_TIMESTAMP
        """

        with conn.cursor() as cur:
            cur.execute(delete_sql, (question_id,))
            if similarities:
                data = [
                    (
                        question_id,
                        int(item["similar_question_id"]),
                        float(item["score_final"]),
                        float(item["score_full"]),
                        float(item["score_stem"]),
                        float(item["score_opts"]),
                        float(item["score_ans"]),
                    )
                    for item in similarities
                ]
                cur.executemany(insert_sql, data)
        conn.commit()

    def replace_question_similarity_cache(self, question_id: int, similarities: list[dict[str, Any]]) -> None:
        conn = self._get_conn()
        delete_sql = "DELETE FROM question_similarity_cache WHERE question_id = %s"
        insert_sql = """
            INSERT INTO question_similarity_cache (
              question_id,
              type,
              similar_question_id,
              score_final,
              score_full,
              score_stem,
              score_opts,
              score_ans,
              pct_final,
              pct_full,
              pct_stem,
              pct_opts,
              pct_ans
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
              type = VALUES(type),
              score_final = VALUES(score_final),
              score_full = VALUES(score_full),
              score_stem = VALUES(score_stem),
              score_opts = VALUES(score_opts),
              score_ans = VALUES(score_ans),
              pct_final = VALUES(pct_final),
              pct_full = VALUES(pct_full),
              pct_stem = VALUES(pct_stem),
              pct_opts = VALUES(pct_opts),
              pct_ans = VALUES(pct_ans),
              updated_at = CURRENT_TIMESTAMP
        """

        with conn.cursor() as cur:
            cur.execute(delete_sql, (question_id,))
            if similarities:
                data = [
                    (
                        question_id,
                        int(item["type"]),
                        int(item["similar_question_id"]),
                        float(item["score_final"]),
                        float(item["score_full"]),
                        float(item["score_stem"]),
                        float(item["score_opts"]),
                        float(item["score_ans"]),
                        float(item["pct_final"]),
                        float(item["pct_full"]),
                        float(item["pct_stem"]),
                        float(item["pct_opts"]),
                        float(item["pct_ans"]),
                    )
                    for item in similarities
                ]
                cur.executemany(insert_sql, data)
        conn.commit()
