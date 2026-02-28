# Methodology Report

## Project
Question Similarity (CPU-only, MySQL + FAISS, Windows)

## Goal
Large MySQL question bank থেকে high-precision semantic similarity বের করা, যাতে:

- same-type only matching হয় (`type=2` শুধু `type=2`, `type=1` শুধু `type=1`)
- fast shortlist + accurate rerank পাওয়া যায়
- ফলাফল MySQL cache table-এ save করা যায়

---

## Model Used

- Primary embedding model: `BAAI/bge-small-en-v1.5`
- Fallback model: `all-MiniLM-L6-v2`
- Framework: `sentence-transformers`
- Device: CPU only
- Embeddings: L2-normalized (`normalize_embeddings=True`)
- Similarity base metric: cosine (FAISS IP over normalized vectors)

---

## Data Sources

### MySQL Tables
- `questions`
- `question_ans`

### Canonical Fields Built Per Question
- `stem` (from `question_title`, fallback from `question_and_answers`)
- `options` (ordered by `sl_no`)
- `correct_text` / `answer_key` depending on question type

HTML stripping + whitespace normalization করা হয় deterministic format-এ।

---

## Indexing Methodology

## Stage 1: Canonicalization
প্রতি question-এর জন্য:

- clean stem text
- clean option texts (`A..E`)
- type-specific answer representation:
  - SBA (`type=2`): correct option text + vector
  - TF (`type=1`): per-option labels (`T/F`) + answer key

## Stage 2: Embedding
Compute করা হয়:

- `stem_vec`
- `opts_vec`
- `full_vec`
- option-level vectors (`option_vec` per `sl_no`)
- SBA correct option vector (`correct_vec`)

## Stage 3: Storage

### FAISS files
- `data/full.index`
- `data/stem.index`
- `data/opts.index`

### SQLite (`data/meta.sqlite`)
- `question_index` (payload/meta)
- `question_vectors` (stem/opts/full vectors)
- `option_vectors` (per-option vectors)
- `question_correct` (type, correct_text/correct_vec or answer_key)

---

## Retrieval + Reranking Methodology

Two-stage architecture ব্যবহার করা হয়েছে (scalable, not O(N^2)):

## Stage A: Shortlist (Fast)
- FAISS `full.index` search
- shortlist size:
  - `top_k * FAISS_SEARCH_MULTIPLIER`
  - bounded by `FAISS_SHORTLIST_MIN` and `FAISS_SHORTLIST_MAX`
- self বাদ
- same-type filter applied first

## Stage B: Rerank (Accurate)
Shortlisted candidates-এর ওপর type-specific reranking:

---

## SBA (`type=2`) Rerank Logic

### Scores
1. `score_stem` = cosine(query_stem, cand_stem)
2. `score_ans` = cosine(query_correct_vec, cand_correct_vec)  
   (letter match না, correct option meaning match)
3. `score_opts` = order-independent permutation alignment over option vectors

### Final SBA Score
`score_final = 0.60*score_stem + 0.25*score_ans + 0.15*score_opts`

### Guards
- যদি `score_stem < SBA_MIN_STEM_SCORE` → candidate reject
- যদি `score_ans < SBA_MIN_CORRECT_SCORE` → penalty (`score_final *= 0.75`)

---

## TF (`type=1`) Rerank Logic

Label-constrained permutation matching (5! permutations):

- Pair valid only if label matches (`T↔T`, `F↔F`)
- mismatch permutation invalid

### Scores
- `score_T` = average cosine over matched TRUE pairs
- `score_F` = average cosine over matched FALSE pairs
- যদি TRUE বা FALSE side missing থাকে, corresponding weight 0 করে অন্য side-এ weight re-normalize
- `final_tf = wT*score_T + wF*score_F`
  - `wT = TF_WEIGHT_TRUE`
  - `wF = TF_WEIGHT_FALSE`

### Final TF Score
`score_final = TF_SCORE_WEIGHT_STEM*score_stem + TF_SCORE_WEIGHT_OPTS*final_tf`

### Additional Field
- `score_ans = matched_pairs_with_same_label / 5.0`

### Guard
- `final_tf >= TF_MIN_OPT_SCORE` না হলে reject

---

## MySQL Cache Writing

Target table: `question_similarity_cache`

Stored per pair:
- raw scores: `score_final`, `score_full`, `score_stem`, `score_opts`, `score_ans`
- percent scores: `pct_final`, `pct_full`, `pct_stem`, `pct_opts`, `pct_ans`
- `type`, `question_id`, `similar_question_id`

Percent conversion rule:
- `pct = round(clamp(score,0,1) * 100, 2)`

Per `question_id` top-K candidates save করা হয় threshold filter সহ।

---

## API Methodology

Endpoint: `POST /v1/similarity/search`

- `question_id` দিলে indexed vectors/meta থেকে query তৈরি
- raw payload দিলে `type` mandatory
- same-type only candidates
- shortlist + rerank identical to cache job
- response includes:
  - `query_type`
  - score breakdown
  - TF debug fields for type=1: `score_t`, `score_f`
  - snippet (`stem`, `options`, `correct_text`/`answer_key`)

---

## Config Summary

### SBA
- `SBA_SCORE_WEIGHT_STEM=0.60`
- `SBA_SCORE_WEIGHT_CORRECT=0.25`
- `SBA_SCORE_WEIGHT_OPTS=0.15`
- `SBA_MIN_CORRECT_SCORE=0.85`
- `SBA_MIN_STEM_SCORE=0.75`

### TF
- `TF_SCORE_WEIGHT_STEM=0.45`
- `TF_SCORE_WEIGHT_OPTS=0.55`
- `TF_WEIGHT_TRUE=0.60`
- `TF_WEIGHT_FALSE=0.40`
- `TF_MIN_OPT_SCORE=0.80`

### Shortlist
- `FAISS_SEARCH_MULTIPLIER=10`
- `FAISS_SHORTLIST_MIN=200`
- `FAISS_SHORTLIST_MAX=400`

---

## Scalability Notes

- All-pairs similarity করা হয় না
- FAISS shortlist হওয়ায় rerank cost limited
- Resume support via `.state.json`
- CPU-only compatible design

---

## Validation Queries

Cross-type pair should be zero:

```sql
SELECT COUNT(*)
FROM question_similarity_cache c
JOIN questions q ON q.id = c.similar_question_id
WHERE c.type <> q.type;
```

Type-specific inspect:

```sql
SELECT *
FROM question_similarity_cache
WHERE type = 2 AND question_id = 253674
ORDER BY score_final DESC;
```

