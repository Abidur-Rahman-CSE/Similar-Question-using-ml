-- Add `type` column and same-type query index to question_similarity_cache.
-- Idempotent: checks column/index existence before applying changes.

SET @db_name := DATABASE();

-- 1) Add column `type` if missing.
SET @has_type_col := (
  SELECT COUNT(*)
  FROM information_schema.COLUMNS
  WHERE TABLE_SCHEMA = @db_name
    AND TABLE_NAME = 'question_similarity_cache'
    AND COLUMN_NAME = 'type'
);
SET @sql_add_type := IF(
  @has_type_col = 0,
  'ALTER TABLE question_similarity_cache ADD COLUMN type INT NOT NULL DEFAULT 0 AFTER question_id',
  'SELECT ''question_similarity_cache.type already exists'' AS info'
);
PREPARE stmt_add_type FROM @sql_add_type;
EXECUTE stmt_add_type;
DEALLOCATE PREPARE stmt_add_type;

-- 2) Add index idx_type_question(type, question_id, score_final) if missing.
SET @has_idx_type_question := (
  SELECT COUNT(*)
  FROM information_schema.STATISTICS
  WHERE TABLE_SCHEMA = @db_name
    AND TABLE_NAME = 'question_similarity_cache'
    AND INDEX_NAME = 'idx_type_question'
);
SET @sql_add_idx := IF(
  @has_idx_type_question = 0,
  'ALTER TABLE question_similarity_cache ADD INDEX idx_type_question (type, question_id, score_final)',
  'SELECT ''idx_type_question already exists'' AS info'
);
PREPARE stmt_add_idx FROM @sql_add_idx;
EXECUTE stmt_add_idx;
DEALLOCATE PREPARE stmt_add_idx;

-- 3) Backfill type from questions table when available.
SET @has_questions_table := (
  SELECT COUNT(*)
  FROM information_schema.TABLES
  WHERE TABLE_SCHEMA = @db_name
    AND TABLE_NAME = 'questions'
);
SET @sql_backfill := IF(
  @has_questions_table > 0,
  'UPDATE question_similarity_cache c JOIN questions q ON q.id = c.question_id SET c.type = q.type',
  'SELECT ''questions table not found; run manual fallback backfill for question_similarity_cache.type'' AS warning'
);
PREPARE stmt_backfill FROM @sql_backfill;
EXECUTE stmt_backfill;
DEALLOCATE PREPARE stmt_backfill;

-- Fallback example (when `questions` table is unavailable in a given environment):
-- UPDATE question_similarity_cache
-- SET type = 1
-- WHERE type = 0;
