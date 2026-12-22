"""Connects Alembic to the database. Alembic runs this file for every command."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, make_url, pool

from app.config import database_url

config = context.config
fileConfig(config.config_file_name, disable_existing_loggers=False)


def run_migrations() -> None:
    """Connect and run the migrations this database has not had yet."""
    # The tests pass the URL of their own database.
    url = make_url(config.attributes.get("url") or database_url())
    # Alembic connects through SQLAlchemy, which must be told to use psycopg 3.
    url = url.set(drivername="postgresql+psycopg")

    # NullPool: one connection, closed right after use.
    engine = create_engine(url, poolclass=pool.NullPool)
    with engine.connect() as connection:
        # No models to compare with: our migrations are plain SQL.
        context.configure(connection=connection, target_metadata=None)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    raise SystemExit("Offline mode (--sql) is not supported.")
run_migrations()
