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

## 2. "Not found" threshold 0.10, and a prompt line for broad questions

**Date:** 2026-12-22 (before: threshold 0.20)

**Decision:**

1. Gemini is not called when the best chunk scores below 0.10. This only stops obvious
   junk; Gemini judges the rest.
2. The prompt allows questions about the document as a whole (topic, summary,
   conclusions) to be answered from what the excerpts show, saying so in the answer.

**Why not 0.20:** it came from three off-topic questions (at most 0.19) and a weakest real
question of 0.27. With more questions the groups overlap, so no score separates them: on
transformer.pdf "Who are the authors?" scores 0.154, "How do I learn a new language
quickly?" 0.356. The 0.19 was probably measured with smaller chunks: 300/60 gives 0.193,
800/150 gives 0.143.

**Evidence:** Gemini's final answers on transformer.pdf (a paper) and on lecture notes
(63 pages, mostly short slides), judged by reading them:

| Questions answered | Before (0.20) | 0.10 only | 0.10 + first 2 chunks | 0.10 + first 2 chunks + prompt line | **Chosen: 0.10 + prompt line** |
|---|---|---|---|---|---|
| Paper, broad (6) | 0 | 0 | 4 | 5 | **4** |
| Notes, broad (5) | 1 | 1 | 1, 2 more in some runs | 4 | **4** |
| Paper, specific (15) | 15 | 15 | 15 | not measured | **15** |
| Notes, specific (10) | 8 | 8 | 8 | not measured | **9** |
| Off-topic refused (18) | 18 | 18 | 18 | 6 of 6 tried | **18** |
| Off-topic sent to Gemini (18) | 8 | 16 | 16 | 16 | **16** |

The notes name no author, so refusing "Who are the authors?" is correct there and is not
counted. In the final measurement, 0 of 35 answers cited nothing.

**Lowering the filter alone changed no answer.** For broad questions, search often misses
the useful chunks, and the old prompt made Gemini refuse even when it had them.

**Rejected: always adding the first 2 chunks.** With the prompt line in place they gained
one question on the paper (the authors, 5 against 4) and none on the notes, whose first
chunk is only a title. That did not justify a new store method, removing duplicates and
sources without a score. The 4 is generous: "Explain this paper in simple terms" was
counted but is weak, and other broad answers are vaguer without the first chunks.

**Accepted loss:** "What hardware did the authors train on?" said "8 P100 GPUs" in 5 of 5
runs before, and in 1 of 5 now (otherwise "P100 GPUs"). "How many GPUs were used?" still
answers 8.

**Still failing:**

- Paper: "Who are the authors?" is refused; "What are the limitations?" describes problems
  of the field, not of the paper.
- Notes: "What are the main conclusions?" only lists topics; "What is Monte Carlo
  simulation?" is named but not explained.

**Later:**

- Create a summary of each document at upload and use it for broad questions. It needs a
  new column and one more Gemini call per upload, so not before Alembic is in place.
- Monte Carlo is a separate search problem: the page that explains it ranks 7th, and only
  the top 5 are sent.

**Limits:** two documents. Broad questions ran three times per option before the choice;
the final measurement and the specific and off-topic questions ran once, except the
hardware question. More off-topic questions now use the Gemini free-tier limit per minute.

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

**Schema changes:** with Alembic migrations since decision 11. Before that, changing the schema meant deleting all data.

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

The 0.20 threshold (decision 2) still separates the two groups. Decision 2 recorded off-topic scores up to 0.19; the cause of the lower 0.14 here is not known. (Later: the threshold is now 0.10 and the cause is probably the chunk size, see decision 2.) The test `test_search_gives_the_same_scores_as_retrieve` keeps checking the equality.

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

## 8. Continuous integration with GitHub Actions

**Date:** 2026-12-17

**Decision:** one workflow, `.github/workflows/ci.yml`, runs on every pull request and on every push to `main`. It uses Python 3.12 on an Ubuntu runner and, in `backend/`, runs `ruff check .`, `ruff format --check .` and `pytest`. A failing step turns the check red.

**Choices:**

1. **Database tests run against a real database** (a `pgvector/pgvector:pg17` service container, the same image as in development). Rejected: skipping them in CI, which would leave the SQL untested.
2. **CPU-only torch, pip downloads cached.** torch is installed first from PyTorch's CPU index; on Linux the default index also installs about 2-3 GB of GPU libraries that a runner without a GPU cannot use.
3. **The embedding model is cached between runs** (the Hugging Face cache folder), so it is not downloaded again each time.
4. **No real secrets in CI.** Tests never call Gemini (they use fakes). The database password is a throwaway value written in the workflow, valid only inside the temporary CI database.
5. **Database tests fail in CI instead of skipping.** CI sets `REQUIRE_DATABASE=1`; without it (on the laptop with Docker off) they still skip. A skipped test in CI would show green without checking anything.
6. **Notebooks are excluded from ruff** (`backend/ruff.toml`). They are exploration, not app code.

**Why:** checks so far ran only when remembered, on one Windows laptop. CI runs them on a clean Linux machine for every change, so a broken change is seen before it is merged, and "works on my machine" problems (a missing package, a Windows-only path) show up early.

**Limits:** a run takes about 1.5 minutes, mostly installing packages, which the download caches do not avoid. Merging is blocked on a red check since decision 9.

## 9. `main` is protected: pull request and green CI required

**Date:** 2026-12-19

**Decision:** a GitHub ruleset, `protect-main`, applies to the default branch (`main`):

1. Changes only through a pull request; direct pushes are refused.
2. The CI check `test` (the job in `ci.yml`) must pass before merging.
3. Deleting `main` and force pushes (rewriting its history) are blocked.
4. **0 required approvals.** There is one developer, and GitHub does not let anyone approve their own pull request, so 1 would block every merge.
5. **Empty bypass list:** the rules apply to everyone, including the repository owner.
6. **"Require branches to be up to date" is off.** It forces an extra update step whenever `main` has moved, which is mostly a chore for one developer.

**Why:** until now CI only reported; a red check could still be merged, and a commit was once pushed straight to `main` by mistake. Now GitHub itself refuses both.

**Evidence:** a test push of an empty commit to `main` was rejected with `GH013: Repository rule violations` ("Changes must be made through a pull request", "Required status check "test" is expected").

**Limits:** the rule is configured in GitHub's settings, not in a file in the repository, so it is recorded here. If the CI job is renamed, the required check `test` must be updated in the ruleset, or every pull request waits forever for a check that never runs.

## 10. Requirements split into app, dev and notebook

**Date:** 2026-12-22

**Decision:** three files in `backend/`, all with exact versions. The dev and notebook files start with `-r requirements.txt`, so they include the app's packages.

| File | For | Own packages |
|---|---|---|
| `requirements.txt` | running the app (a server) | 75 (78 since decision 11) |
| `requirements-dev.txt` | development and CI: pytest, ruff | 4 |
| `requirements-notebook.txt` | `notebooks/`: Jupyter | 24 |

**Options considered:** two files (app with tests, notebook), which would put test tools on the server; leaving one file until deployment.

**Why:** a server should install only what the app needs: a smaller image and fewer packages to keep secure. Faster CI is not the reason; the saving is expected to be a few seconds.

**Cost:** `pip freeze > requirements.txt` must not be used any more, because it writes every installed package into one file. After installing a package, copy its new lines from `pip freeze` into the right file by hand.

## 11. Database changes with Alembic migrations

**Date:** 2026-12-22

**Decision:** the tables are created and changed by numbered migrations in `backend/migrations/versions`, run with `alembic upgrade head`. `schema.sql` and its Docker mount are removed; migration `0001` holds the same SQL.

**Choices:**

1. **Plain SQL in the migrations.** There is no ORM (decision 6), so Alembic cannot write migrations by comparing models with the database. SQLAlchemy is installed because Alembic needs it to connect; the app does not use it.
2. **One description of the schema.** Keeping `schema.sql` next to the migrations would let the two drift apart.
3. **Migrations are run by hand, not when the app starts.** A person should see a failed migration, and two servers starting together should not both migrate.
4. **Migration `0001` cannot be undone.** That would delete every document.
5. **Tests build their database with the migrations,** so CI checks them on every pull request. One test fails if two branches each add a "newest" migration.

**Existing database:** it already had the tables, so it is marked with `alembic stamp head`, which records the version and runs nothing. This is only safe when the tables match, which was checked first.

**Evidence:** `pg_dump --schema-only` of a database built from `schema.sql` and one built by Alembic differ only in the `alembic_version` table, and the development database was identical to `schema.sql`. On a restored copy of it, stamping, adding a column and undoing that kept all rows (1 document, 53 chunks).

**Cost:** three packages (alembic, SQLAlchemy, Mako), and one step to remember: after pulling a new migration, run `alembic upgrade head`, or the app fails with errors about missing columns.
