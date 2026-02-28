CREATE TABLE IF NOT EXISTS question_similarities (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  question_id INT NOT NULL,
  similar_question_id INT NOT NULL,
  score_final FLOAT NOT NULL,
  score_full FLOAT NOT NULL,
  score_stem FLOAT NOT NULL,
  score_opts FLOAT NOT NULL,
  score_ans FLOAT NOT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  UNIQUE KEY uq_pair (question_id, similar_question_id),
  INDEX idx_question (question_id, score_final)
);
