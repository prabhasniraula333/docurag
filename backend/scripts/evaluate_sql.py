"""Check that searching in SQL gives the same results as searching in Python."""

import sys

import psycopg

from app.config import database_url
from app.rag.embed import MODEL_NAME
from app.rag.pipeline import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    build_records,
    embed_question,
)
from app.rag.retrieve import retrieve
from app.store_postgres import PostgresStore
from scripts.eval_set import EVAL_SET, OFF_TOPIC
from scripts.evaluate import TOP_K, first_rank_with_answer


def same_results(from_sql: list[dict], from_python: list[dict]) -> bool:
    """True if both lists hold the same chunks, in order, with equal scores."""
    return len(from_sql) == len(from_python) and all(
        a["text"] == b["text"] and abs(a["score"] - b["score"]) < 1e-5
        for a, b in zip(from_sql, from_python, strict=True)
    )


def compare(store: PostgresStore, document_id: str, records: list[dict]) -> None:
    """Run every question both ways and print a summary."""
    reciprocal_ranks = []
    best_in_document = []
    best_off_topic = []
    differences = 0

    questions = [(item["question"], item) for item in EVAL_SET]
    questions += [(question, None) for question in OFF_TOPIC]

    for question, item in questions:
        vector = embed_question(question)
        from_sql = store.search(document_id, vector, TOP_K)

        if not same_results(from_sql, retrieve(vector, records, TOP_K)):
            differences += 1
            print(f"DIFFERENT: {question}")

        if item is None:
            best_off_topic.append(from_sql[0]["score"])
        else:
            rank = first_rank_with_answer(from_sql, item["answer_substring"])
            reciprocal_ranks.append(1 / rank if rank else 0)
            best_in_document.append(from_sql[0]["score"])

    print(f"Questions that differ   : {differences} of {len(questions)}")
    print(f"MRR (SQL)               : {sum(reciprocal_ranks) / len(EVAL_SET):.3f}")
    print(f"Highest off-topic score : {max(best_off_topic):.2f}")
    print(f"Lowest in-document score: {min(best_in_document):.2f}")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m scripts.evaluate_sql path/to/transformer.pdf")

    records = build_records(sys.argv[1])
    store = PostgresStore()
    try:
        document_id = store.add(
            "evaluation.pdf",
            records,
            MODEL_NAME,
            DEFAULT_CHUNK_SIZE,
            DEFAULT_OVERLAP,
        )
        try:
            compare(store, document_id, records)
        finally:
            # Remove the temporary document; its chunks are deleted with it.
            with psycopg.connect(database_url()) as conn:
                conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))
    finally:
        store.close()


if __name__ == "__main__":
    main()
