from pathlib import Path

import psycopg
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory

ALEMBIC_INI = Path(__file__).parents[1] / "alembic.ini"


def newest_versions():
    return ScriptDirectory.from_config(Config(str(ALEMBIC_INI))).get_heads()


def database_version(test_url):
    with psycopg.connect(test_url) as conn:
        return conn.execute("SELECT version_num FROM alembic_version").fetchall()


def test_there_is_exactly_one_newest_migration():
    # Two branches that each add a migration would give two.
    assert len(newest_versions()) == 1


def test_an_empty_database_is_migrated_to_the_newest_version(test_url):
    with psycopg.connect(test_url) as conn:
        rows = conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
        ).fetchall()

    assert {"documents", "chunks"} <= {name for (name,) in rows}
    assert database_version(test_url) == [(newest_versions()[0],)]


def test_a_database_from_before_alembic_keeps_its_data(test_url, alembic_config):
    with psycopg.connect(test_url) as conn:
        document_id = conn.execute(
            "INSERT INTO documents "
            "(filename, embedding_model, chunk_size, chunk_overlap) "
            "VALUES ('old.pdf', 'test-model', 800, 150) RETURNING id"
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO chunks (document_id, chunk_index, page, text, embedding) "
            "VALUES (%s, 0, 1, 'hello', array_fill(0, ARRAY[384])::vector)",
            (document_id,),
        )
        # Now it looks like a database made by schema.sql: tables, but no version.
        conn.execute("DROP TABLE alembic_version")

    command.stamp(alembic_config, "head")
    command.upgrade(alembic_config, "head")

    assert database_version(test_url) == [(newest_versions()[0],)]
    with psycopg.connect(test_url) as conn:
        text = conn.execute(
            "SELECT text FROM chunks WHERE document_id = %s", (document_id,)
        ).fetchall()
    assert text == [("hello",)]
