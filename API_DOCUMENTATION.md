# API Documentation

## Base URL

- Local: `http://127.0.0.1:8010`

## Run API

```powershell
uvicorn src.api.main:app --host 0.0.0.0 --port 8010
```

---

## 1) Health Check

### Endpoint

- `GET /health`

### Example

```powershell
Invoke-RestMethod -Method Get -Uri http://127.0.0.1:8010/health
```

### Example Response

```json
{
  "status": "ok",
  "mysql": "ok",
  "embed_model": "BAAI/bge-small-en-v1.5",
  "faiss": {
    "index_exists": true,
    "data_dir": "data",
    "index_type": "hnsw",
    "vector_size": 384,
    "points": 253471,
    "faiss_full_rows": 260100,
    "active_questions": 253471,
    "last_updated_at": "2026-02-28 11:40:21"
  },
  "lock": {
    "held": false,
    "info": null
  },
  "message": "ready"
}
```

---

## 2) Similarity Search

### Endpoint

- `POST /v1/similarity/search`

### Matching Rules

- Same-type only:
  - `type=2` compares only with `type=2`
  - `type=1` compares only with `type=1`
- Two-stage ranking:
  - Stage-1: FAISS shortlist on `full.index`
  - Stage-2: SBA/TF rerank with option-level logic

### Request Body

You can send either:

1. `question_id` (recommended), or
2. raw payload (`type` is required)

Fields:

- `question_id` (int, optional)
- `type` (int, required for raw payload)
- `question_title` (string, optional)
- `options` (array, optional for raw)
  - `sl_no` (string, e.g. `A`)
  - `answer` (string)
  - `correct_ans` (string, optional)
- `top_k` (int, default env-based)
- `filters` (optional)
  - `subject_id` (int)
  - `chapter_id` (int)
  - `topic_id` (int)
- `min_score` (float, `0.0..1.0`, compared against `score_final`)

### Example A: Search by question_id

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8010/v1/similarity/search" `
  -ContentType "application/json" `
  -Body '{"question_id":253674,"top_k":20,"min_score":0.65}'
```

### Example B: Raw SBA

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8010/v1/similarity/search" `
  -ContentType "application/json" `
  -Body '{
    "type":2,
    "question_title":"Which blood group is known as universal donor?",
    "options":[
      {"sl_no":"A","answer":"A positive"},
      {"sl_no":"B","answer":"B positive"},
      {"sl_no":"C","answer":"AB positive"},
      {"sl_no":"D","answer":"O negative","correct_ans":"D"}
    ],
    "top_k":10,
    "min_score":0.65
  }'
```

### Example C: Raw TF

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8010/v1/similarity/search" `
  -ContentType "application/json" `
  -Body '{
    "type":1,
    "question_title":"Select true statements about the liver.",
    "options":[
      {"sl_no":"A","answer":"It is the largest gland","correct_ans":"T"},
      {"sl_no":"B","answer":"It stores bile in hepatocytes","correct_ans":"F"},
      {"sl_no":"C","answer":"It receives blood from portal vein","correct_ans":"T"},
      {"sl_no":"D","answer":"It has only endocrine function","correct_ans":"F"},
      {"sl_no":"E","answer":"Kupffer cells are present","correct_ans":"T"}
    ],
    "top_k":10,
    "min_score":0.65
  }'
```

### Response Format

Returns list sorted by `score_final` descending.

Per candidate:

- `query_type`
- `question_id`
- `type`
- `score_full`, `score_stem`, `score_opts`, `score_ans`
- `score_t`, `score_f` (TF debug; null for SBA)
- `score_final`
- `pct_full`, `pct_stem`, `pct_opts`, `pct_ans`, `pct_final`
- `subject_id`, `chapter_id`, `topic_id`
- `snippet.stem`, `snippet.options`, `snippet.correct_text`, `snippet.answer_key`

---

## 3) Real-time Ingestion

### 3.1 Upsert Single Question

#### Endpoint

- `POST /v1/index/upsert`

#### Request

```json
{
  "question_id": 253681
}
```

#### PowerShell

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8010/v1/index/upsert" `
  -ContentType "application/json" `
  -Body '{"question_id":253681}'
```

#### Example Response

```json
{
  "status": "ok",
  "question_id": 253681,
  "type": 2,
  "faiss_rows": {
    "inserted": 0,
    "updated": 1,
    "skipped": 0
  },
  "message": "upserted"
}
```

Notes:

- New question হলে `inserted` বাড়বে।
- Edited question হলে append+tombstone strategy অনুযায়ী `updated` বাড়বে।

---

### 3.2 Upsert Multiple Questions

#### Endpoint

- `POST /v1/index/bulk_upsert`

#### Request

```json
{
  "question_ids": [253681, 253682, 253683]
}
```

#### PowerShell

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8010/v1/index/bulk_upsert" `
  -ContentType "application/json" `
  -Body '{"question_ids":[253681,253682,253683]}'
```

#### Example Response

```json
{
  "status": "ok",
  "requested": 3,
  "ok": 3,
  "failed": 0,
  "faiss_rows": {
    "inserted": 1,
    "updated": 2,
    "skipped": 0
  },
  "results": [
    {"question_id": 253681, "status": "ok", "message": "upserted", "type": 2},
    {"question_id": 253682, "status": "ok", "message": "upserted", "type": 1},
    {"question_id": 253683, "status": "ok", "message": "upserted", "type": 2}
  ]
}
```

---

### 3.3 Index Status

#### Endpoint

- `GET /v1/index/status`

#### PowerShell

```powershell
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:8010/v1/index/status"
```

#### Example Response

```json
{
  "status": "ok",
  "faiss": {
    "index_exists": true,
    "data_dir": "data",
    "index_type": "hnsw",
    "vector_size": 384,
    "points": 253471,
    "faiss_full_rows": 260100,
    "active_questions": 253471,
    "last_updated_at": "2026-02-28 11:40:21"
  },
  "option_vector_questions": 253457,
  "question_correct_rows": 252914,
  "lock": {
    "held": false,
    "info": null
  }
}
```

---

## 4) Concurrency / Lock

- File lock path: `data/.index.lock` (configurable via `INDEX_LOCK_PATH`)
- Write operations with lock:
  - `build_index` job
  - `build_similarity_cache` job
  - `POST /v1/index/upsert`
  - `POST /v1/index/bulk_upsert`

If lock busy:

- HTTP `423`
- Message: `"index is busy, try later"`

---

## 5) Common Errors

- `400`: raw search payload without `type`
  - `"type is required for raw payload searches"`
- `404`: question not found/inactive for upsert বা search by id
- `423`: index lock busy
  - `"index is busy, try later"`
- `503`: startup/health dependency issue

---

## 6) Practical Notes

- `min_score` is applied on reranked `score_final` (not raw FAISS `score_full`).
- Raw TF payloadে `correct_ans` labels (`T/F`) না দিলে TF rerank quality কমে যাবে।
- For stable production flow:
  1. DB insert/update question
  2. call `/v1/index/upsert`
  3. then search API ব্যবহার করো
