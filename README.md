# Question Similarity (CPU-only, MySQL + FAISS, Windows)

High-precision semantic similarity for question banks with:

- FAISS shortlist (fast)
- option-level reranking (accurate)
- same-type only matching

## Matching Rules

- `type=2` (SBA) compares only against `type=2`
- `type=1` (TF multi) compares only against `type=1`

### SBA scoring (priority)

1. stem/title similarity (highest)
2. correct option meaning similarity (second)
3. other options permutation similarity (third)

Formula:

- `final = 0.60*stem + 0.25*correct + 0.15*opts`
- if `correct < SBA_MIN_CORRECT_SCORE`, penalty applied (`final *= 0.75`)
- if `stem < SBA_MIN_STEM_SCORE`, candidate rejected

### TF scoring

- Option alignment is order-independent using permutation matching
- Label constraints are strict (`T` must match `T`, `F` must match `F`)
- Invalid label-mismatch permutations are rejected
- Separate option similarity components are computed:
  - `score_T` = avg cosine over matched TRUE pairs
  - `score_F` = avg cosine over matched FALSE pairs
  - `final_tf = TF_WEIGHT_TRUE*score_T + TF_WEIGHT_FALSE*score_F`
  - If one side is missing (no T or no F), weights are re-normalized to the available side

Formula:

- `final = 0.45*stem + 0.55*final_tf`
- require `final_tf >= TF_MIN_OPT_SCORE`

## Two-Stage Pipeline

1. Stage-1 shortlist (FAISS `full.index`)
   - `N = top_k * FAISS_SEARCH_MULTIPLIER`
   - bounded by `FAISS_SHORTLIST_MIN` and `FAISS_SHORTLIST_MAX`
2. Stage-2 rerank
   - SBA/TF permutation-aware scoring using option-level vectors from `meta.sqlite`

## Storage

FAISS + metadata under `./data`:

- `data/full.index`
- `data/stem.index`
- `data/opts.index`
- `data/meta.sqlite`

`meta.sqlite` tables used:

- `question_index`
- `question_vectors`
- `option_vectors` (new)
- `question_correct` (new)
- `faiss_map` (append history + tombstones)
- `faiss_active` (active row mapping used at search time)

## Setup (Windows)

1. Configure env

```powershell
Copy-Item .env.example .env
notepad .env
```

2. Install deps

```powershell
pip install -r requirements.txt
```

3. MySQL migrations

```powershell
Get-Content .\migrations\002_create_question_similarity_cache.sql | mysql -h YOUR_HOST -P YOUR_PORT -u YOUR_USER -p YOUR_DB
Get-Content .\migrations\003_alter_question_similarity_cache_add_type.sql | mysql -h YOUR_HOST -P YOUR_PORT -u YOUR_USER -p YOUR_DB
```

## Build Index

Smoke run:

```powershell
python -m src.jobs.build_index --start-id 257300 --batch-size 100
```

Full run:

```powershell
python -m src.jobs.build_index
```

If you upgraded from an older index format (missing `option_vectors` / `question_correct`), run:

```powershell
python -m src.jobs.build_index --reset-state
```

Full rebuild:

```powershell
python -m src.jobs.build_index --rebuild-index --reset-state
```

## Run API

```powershell
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Health:

```powershell
curl http://localhost:8000/health
```

Similarity by question ID:

```powershell
curl -X POST http://localhost:8000/v1/similarity/search -H "Content-Type: application/json" -d "{\"question_id\":257483,\"top_k\":20,\"min_score\":0.75}"
```

Raw similarity (type is required):

```powershell
curl -X POST http://localhost:8000/v1/similarity/search -H "Content-Type: application/json" -d "{\"type\":2,\"question_title\":\"Which blood group is known as universal donor?\",\"options\":[{\"sl_no\":\"A\",\"answer\":\"A positive\"},{\"sl_no\":\"B\",\"answer\":\"B positive\"},{\"sl_no\":\"C\",\"answer\":\"AB positive\"},{\"sl_no\":\"D\",\"answer\":\"O negative\",\"correct_ans\":\"D\"}],\"top_k\":10,\"min_score\":0.75}"
```

## Real-time Ingestion

New endpoints for immediate vector save on upload/edit:

- `POST /v1/index/upsert`
- `POST /v1/index/bulk_upsert`
- `GET /v1/index/status`

Single upsert (PowerShell):

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/v1/index/upsert `
  -ContentType "application/json" `
  -Body '{"question_id":253681}'
```

Bulk upsert:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/v1/index/bulk_upsert `
  -ContentType "application/json" `
  -Body '{"question_ids":[253681,253682,253683]}'
```

Index status:

```powershell
Invoke-RestMethod -Method Get -Uri http://localhost:8000/v1/index/status
```

Locking:

- Any FAISS/meta write operation uses `data/.index.lock`.
- If lock is held, ingestion API returns HTTP `423` with: `index is busy, try later`.

## Build Similarity Cache

Populates MySQL `question_similarity_cache` using shortlist + rerank:

```powershell
python -m src.jobs.build_similarity_cache --store-k 20 --min-final-score 0.80
```

Resume from a point:

```powershell
python -m src.jobs.build_similarity_cache --start-id 250000
```

Type-only run:

```powershell
python -m src.jobs.build_similarity_cache --type 2
```

## Verify

Inspect one question:

```sql
SELECT * FROM question_similarity_cache WHERE type=2 AND question_id=253674 ORDER BY score_final DESC;
```

Cross-type pairs must be zero:

```sql
SELECT COUNT(*)
FROM question_similarity_cache c
JOIN questions q ON q.id = c.similar_question_id
WHERE c.type <> q.type;
```

## Env Reference

- `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_DB`, `MYSQL_USER`, `MYSQL_PASS`
- `EMBED_MODEL`
- `DATA_DIR`
- `INDEX_LOCK_PATH`, `INDEX_LOCK_TIMEOUT_SEC`, `INDEX_UPSERT_BATCH_SIZE`
- `FAISS_INDEX_TYPE`, `FAISS_HNSW_M`, `FAISS_HNSW_EF_SEARCH`
- `FAISS_SEARCH_MULTIPLIER`, `FAISS_SHORTLIST_MIN`, `FAISS_SHORTLIST_MAX`
- `BATCH_SIZE`, `SIM_CACHE_BATCH_SIZE`, `TOP_K_DEFAULT`
- `SBA_SCORE_WEIGHT_STEM`, `SBA_SCORE_WEIGHT_CORRECT`, `SBA_SCORE_WEIGHT_OPTS`
- `SBA_MIN_CORRECT_SCORE`, `SBA_MIN_STEM_SCORE`
- `TF_SCORE_WEIGHT_STEM`, `TF_SCORE_WEIGHT_OPTS`, `TF_MIN_OPT_SCORE`
