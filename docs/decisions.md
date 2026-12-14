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