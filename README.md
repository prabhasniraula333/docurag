# DocuRAG

Ask questions about a PDF and get answers with numbered sources (page and excerpt).
It uses retrieval-augmented generation (RAG): the PDF is split into chunks, each chunk
becomes a vector, the chunks closest to the question are found in PostgreSQL
(pgvector), and Gemini answers using only those chunks.

## Requirements

- Python 3.12
- Docker Desktop (runs the database)
- A Gemini API key (free tier, from Google AI Studio)

## Setup (once)

Run these in the `backend` folder (Windows PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

`requirements-dev.txt` includes the app's packages (`requirements.txt`) plus the test and
lint tools. To open the notebook, also install `requirements-notebook.txt`.

Then open `backend/.env` and fill in `GEMINI_API_KEY` and a `POSTGRES_PASSWORD` of
your choice. Git ignores `.env`, so these stay on your machine.

## Start the database

Run these in the repository root:

```powershell
$env:COMPOSE_ENV_FILES = "backend/.env"
docker compose up -d
docker compose ps
```

The first line tells Docker Compose where the password is. It lasts for the current
terminal only. Wait until `docker compose ps` shows `healthy`.

Then create or update the tables. Run this in `backend`, the first time and whenever a
`git pull` brings new files in `backend/migrations/versions`:

```powershell
alembic upgrade head
```

Only once, for a database created before Alembic was added (it already has the tables):
run `alembic stamp head` instead. It records the version without changing any table.

To stop the database (your data is kept): `docker compose stop`.
`docker compose down -v` **deletes all stored documents.**

### Change the tables

Each change is a new migration file. In `backend`, with the next free number:

```powershell
alembic revision -m "add summary to documents" --rev-id 0002
```

Write the SQL in the new file (`upgrade` makes the change, `downgrade` undoes it), run
`ruff format .`, then `alembic upgrade head`. `alembic current` shows the version of your
database. Never edit a migration that is already merged: add a new one.

## Run the API

In `backend`, with the virtual environment active:

```powershell
uvicorn app.main:app
```

Open http://127.0.0.1:8000/docs to try it:

- `POST /documents`: upload a PDF (max 20 MB, must contain text). Returns a `document_id`.
- `POST /documents/{document_id}/ask`: ask a question about that document.

Questions and the matching excerpts are sent to Google's Gemini API.

## Tests and checks

In `backend`:

```powershell
pytest
ruff check .
ruff format .
```

The database tests use a separate database, `docurag_test`, which they create and
delete. They are skipped when the database is not running (unless
`REQUIRE_DATABASE=1` is set, as in CI; then they fail).

### Continuous integration

Every pull request and every push to `main` runs the same checks on GitHub
(`.github/workflows/ci.yml`): `ruff check`, `ruff format --check` and `pytest`,
on Linux with Python 3.12 and a temporary PostgreSQL + pgvector database. Results
appear on the pull request and in the repository's **Actions** tab. Run the
checks above locally before pushing to catch problems sooner.

## Evaluation

```powershell
python -m scripts.evaluate path\to\transformer.pdf
python -m scripts.evaluate_sql path\to\transformer.pdf
python -m scripts.evaluate_answers path\to\transformer.pdf
```

`evaluate` measures how well retrieval finds the answers (mean reciprocal rank).
`evaluate_sql` checks that searching in the database gives the same results as
searching in Python. `evaluate_answers` asks Gemini broad, specific and off-topic
questions and prints the final answers to read. It sends excerpts to Google and takes
about 5 minutes, because it pauses to stay under the free-tier limit. Design decisions
and their evidence are in
[docs/decisions.md](docs/decisions.md).
