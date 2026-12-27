import argparse

from lib.augmented_generation import gen_rag_answer
from lib.search_utils import load_movies
from lib.hybrid_search import HybridSearch


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    args = parser.parse_args()

    match args.command:
        case "rag":
            query = args.query

            hs = HybridSearch(load_movies())
            results = hs.rrf_search(query, k=60, limit=5)
            print('Search Results:')
            for res in results.values():
                print(f'- {res["title"]}')

            docs = [
                f"- Title: {r['title']}\n - Description: {r['document']['description'][:300]}\n"
                for r in results.values()
            ]
            answer = gen_rag_answer(query, docs)
            print('\nRAG Response:')
            print(answer)

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
