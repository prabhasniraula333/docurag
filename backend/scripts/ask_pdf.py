import sys

from app.rag.generate import generate_answer
from app.rag.llm import ask_gemini
from app.rag.pipeline import build_records, search

TOP_K = 5


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("Usage: python -m scripts.ask_pdf path/to/file.pdf")

    print("Indexing...")
    records = build_records(sys.argv[1])
    print(f"Indexed {len(records)} chunks. Ask a question (blank line to quit).\n")

    while True:
        question = input("Question: ").strip()
        if not question:
            break

        results = search(question, records, TOP_K)
        try:
            reply = generate_answer(question, results, ask_gemini)
        except RuntimeError as error:
            print(f"Problem: {error}\n")
            continue

        print(f"\nAnswer: {reply['answer']}\n")
        for source in reply["sources"]:
            snippet = " ".join(source["text"].split())[:100]
            print(
                f"  [{source['number']}] page {source['page']}  "
                f"score {source['score']:.2f}  {snippet}..."
            )
        print()


if __name__ == "__main__":
    main()
