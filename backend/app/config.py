import os
from urllib.parse import quote

from dotenv import load_dotenv

# Must match docker-compose.yml.
DB_USER = "docurag"
DB_NAME = "docurag"
DB_HOST = "127.0.0.1"
DB_PORT = 5432


def database_url() -> str:
    """Return the connection string for PostgreSQL.

    If .env sets DATABASE_URL (for example a hosted database), use it as is.
    Otherwise build the URL for the local Docker container from POSTGRES_PASSWORD.
    """
    load_dotenv()
    url = os.environ.get("DATABASE_URL")
    if url:
        return url

    password = os.environ.get("POSTGRES_PASSWORD")
    if not password:
        raise RuntimeError(
            "POSTGRES_PASSWORD is not set. Add it to .env as "
            "POSTGRES_PASSWORD=your-password (Git ignores that file)."
        )
    # quote() escapes characters like @ or / that would break the URL.
    safe_password = quote(password, safe="")
    return f"postgresql://{DB_USER}:{safe_password}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
