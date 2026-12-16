import numpy as np
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.config import database_url
from app.store import DocumentInfo


class PostgresStore:
    """Keeps documents and their chunks in PostgreSQL (pgvector)."""

    def __init__(self, url: str | None = None) -> None:
        self._pool = ConnectionPool(
            url or database_url(),
            min_size=1,
            max_size=5,
            configure=register_vector,
            timeout=10,  # seconds to wait for a connection before giving up
            open=True,
        )

    def add(
        self,
        filename: str,
        records: list[dict],
        embedding_model: str,
        chunk_size: int,
        chunk_overlap: int,
    ) -> str:
        """Store a document and all its chunks in one transaction; return the id."""
        with self._pool.connection() as conn:
            document_id = conn.execute(
                "INSERT INTO documents "
                "(filename, embedding_model, chunk_size, chunk_overlap) "
                "VALUES (%s, %s, %s, %s) RETURNING id",
                (filename, embedding_model, chunk_size, chunk_overlap),
            ).fetchone()[0]
            rows = [
                (
                    document_id,
                    index,
                    record["page"],
                    record["text"],
                    np.array(record["vector"], dtype=np.float32),
                )
                for index, record in enumerate(records)
            ]
            with conn.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO chunks "
                    "(document_id, chunk_index, page, text, embedding) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    rows,
                )
        return str(document_id)

    def get(self, document_id: str) -> DocumentInfo | None:
        """Return the document's details, or None if the id is unknown."""
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT filename FROM documents WHERE id = %s",
                (document_id,),
            ).fetchone()
        if row is None:
            return None
        return DocumentInfo(filename=row[0])

    def search(self, document_id: str, query_vector: list[float], k: int) -> list[dict]:
        """Return the document's k chunks most similar to the query, best first."""
        vector = np.array(query_vector, dtype=np.float32)
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT page, text, 1 - (embedding <=> %s) AS score "
                "FROM chunks WHERE document_id = %s "
                "ORDER BY embedding <=> %s "
                "LIMIT %s",
                (vector, document_id, vector, k),
            ).fetchall()
        return [
            {"page": page, "text": text, "score": score} for page, text, score in rows
        ]

    def close(self) -> None:
        """Close all pooled connections (call when the app shuts down)."""
        self._pool.close()
