# Decisions

## 1. Chunk size 800 characters, overlap 150

**Decision:** split each page into chunks of 800 characters with 150 overlap.

**Evidence** (transformer.pdf, 15 questions, top 5, mean reciprocal rank):

| Size / overlap | MRR |
|---|---|
| 300 / 60 | 0.672 |
| 500 / 100 | 0.717 |
| 650 / 130 | 0.80 |
| 800 / 150 | 0.87 |
| 1000 / 200 | 0.71 |

**Why:** highest MRR. The embedding model reads about 256 word pieces
(roughly 1000 characters), so chunks near that limit lose their tail.

**Limits:** one document and 15 questions, where one question moves MRR by
0.03 to 0.07. Re-check with more documents and after changing the extractor
or the chunker.

## 2. "Not found" threshold 0.20
Chosen from the evaluation: off-topic questions scored at most 0.19, the
weakest real question 0.27. Provisional: three off-topic questions only.

## 3. Language model provider: Gemini free tier behind ask_llm
Chosen because the development laptop (8 GB RAM) is too small for local
models and the Gemini free tier costs nothing. The provider is one function
(ask_gemini), so it can be swapped. Prompts go to Google.

## 4. Database: PostgreSQL + pgvector, running in Docker for development

**Date:** 2026-12-14

**Decision:** use PostgreSQL with the pgvector extension, started with Docker Compose (image `pgvector/pgvector:pg17`), data kept in a named volume.

**Options considered:** Docker; native Windows install (no simple pgvector installer); hosted free tier (Neon, Supabase); SQLite with a vector extension (not the planned stack, weak for concurrent users).

**Why:** matches the planned deployment, one command to start, easy to wipe and recreate, no pgvector build on Windows.

**Risk:** the development laptop has 8 GB RAM, and Docker Desktop's WSL2 VM can take a lot of it. Mitigation: memory cap in `.wslconfig`, and stopping the container when not in use.

**Fallback:** a hosted free tier. Only the connection settings in `.env` would change, because the store keeps a small interface.

## 5. Database schema

**Decision:** two tables, `documents` and `chunks` (chunks cascade-delete with their document). UUID document ids, a nullable `user_id` now (NOT NULL plus a foreign key in the auth phase), `chunk_index` per document, `vector(384)` embeddings, and the embedding model and chunk settings recorded on each document.

**Not stored:** the original PDF. Re-indexing after a change to the chunker or model needs a re-upload. Revisit if that becomes painful.

**No vector index yet:** every search is scoped to one document, so an exact scan over its chunks is fast and always correct. Add HNSW when searching across many documents, after measuring.

**Limit:** `vector(384)` ties the database to all-MiniLM-L6-v2. A different model means a new column or table and re-embedding.

**Schema changes:** the schema file runs only when the volume is created. Until a migration tool (Alembic) is added, changing it means `docker compose down -v` (this deletes all data), then `up` again.

## 6. Similarity search runs in SQL (pgvector), accessed with psycopg 3

**Date:** 2026-12-15

**Decision:** the database ranks chunks with `ORDER BY embedding <=> query LIMIT k` (cosine distance), and the score is `1 - distance`. The store uses plain SQL with psycopg 3 and the `pgvector` Python package, with a connection pool. No ORM.

**Options considered:** (a) search in Python: load every chunk of the document and reuse `retrieve()`; (b) search in SQL.

**Why:** with (a), every question loads all chunks of the document into memory (a 500-page PDF is roughly 1500 chunks of 384 numbers each), and two users asking at once multiply that on an 8 GB laptop. With (b) only k rows leave the database. Plain SQL adds fewer new concepts than an ORM.

**Consequence:** the store interface becomes `add`, `get` and `search`. Embedding the question stays in Python, because the model lives there. `retrieve.py` stays for the evaluation script.

**Verified (2026-12-16):** our vectors are normalized, so `1 - cosine distance` equals the dot product used before. `scripts/evaluate_sql.py` ran all 18 questions (15 real, 3 off-topic) on transformer.pdf through both paths:

| Check | Result |
|---|---|
| Questions where SQL and Python results differ | 0 of 18 |
| MRR through SQL | 0.867 |
| Lowest real-question score | 0.27 |
| Highest off-topic score | 0.14 |

The 0.20 threshold (decision 2) still separates the two groups. Decision 2 recorded off-topic scores up to 0.19; the cause of the lower 0.14 here is not known. The test `test_search_gives_the_same_scores_as_retrieve` keeps checking the equality.

## 7. How the API uses the database

**Date:** 2026-12-16

**Decisions:**

1. **The pipeline only embeds the question** (`embed_question`); the store does the search. Rejected: giving the pipeline the store, which would tie it to the database and make its tests need one.
2. **`store.get` returns only the filename** (`DocumentInfo`), never the chunks, so checking that a document exists loads nothing else.
3. **The document id in the URL is typed as a UUID.** A badly formed id gets 422 from FastAPI before any database query; a well-formed unknown id gets 404.
4. **`add` takes the embedding model and chunk settings as arguments**, so the database records the values actually used, not assumed defaults.
5. **One interface, two stores.** `DocumentStore` (a Protocol) lists `add`, `get`, `search`. The app always uses `PostgresStore`; `InMemoryStore` is only for API tests, so they run without Docker. There is no fallback: if the database is down, requests fail.
6. **The store is created on the first request, not at import**, so importing the app (as the tests do) opens no connections. A lock prevents two first requests from creating two pools. The pool closes at shutdown.
7. **Database unreachable gives 503** "Database is unavailable", without connection details. The pool waits at most 10 seconds for a connection.

**Evidence:** 17 API tests (in-memory store), 7 tests against a real test database (`docurag_test`), and a manual check that a document still answers after a server restart.

**Known limit:** uploading a large PDF blocks one server worker while it is embedded, and two uploads at once compete for CPU and memory on an 8 GB laptop. Revisit (background job or upload queue) if uploads become slow or frequent.