import argparse

from lib.augmented_generation import gen_answer, gen_citations, gen_rag, gen_summarize
from lib.search_utils import load_movies
from lib.hybrid_search import HybridSearch


def main() -> None:
    parser = argparse.ArgumentParser(description='Retrieval Augmented Generation CLI')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    rag_parser = subparsers.add_parser('rag', help='Perform RAG (search + generate answer)')
    rag_parser.add_argument('query', type=str, help='Search query')
    rag_parser.add_argument('--limit', type=int, default=5, help='Max results')

    summ_parser = subparsers.add_parser('summarize', help='Multi-document summarization that synthesizes search results')
    summ_parser.add_argument('query', type=str, help='Search query')
    summ_parser.add_argument('--limit', type=int, default=5, help='Max results')

    cit_parser = subparsers.add_parser('citations', help='Citation-aware answer command that references its sources')
    cit_parser.add_argument('query', type=str, help='Search query')
    cit_parser.add_argument('--limit', type=int, default=5, help='Max results')

    q_parser = subparsers.add_parser('question', help='Conversational question-answering command for direct responses')
    q_parser.add_argument('query', type=str, help='Search query')
    q_parser.add_argument('--limit', type=int, default=5, help='Max results')

    args = parser.parse_args()

    if args.command in ['rag', 'summarize', 'citations', 'question']:
        query = args.query
        hs = HybridSearch(load_movies())
        results = hs.rrf_search(query, k=60, limit=args.limit)
        print('Search Results:')
        for res in results.values():
            print(f'  - {res["title"]}')
        docs = [
            f"- Title: {r['title']}\n - Description: {r['document']['description']}\n"
            for r in results.values()
        ]


    match args.command:
        case 'rag':
            answer = gen_rag(query, docs)
            print('\nRAG Response:')
            print(answer)

        case 'summarize':
            answer = gen_summarize(query, docs)
            print('\nLLM Summary:')
            print(answer)

        case 'citations':
            answer = gen_citations(query, docs)
            print('\nLLM Answer:')
            print(answer)

        case 'question':
            answer = gen_answer(query, docs)
            print('\nAnswer:')
            print(answer)

        case _:
            parser.print_help()


if __name__ == '__main__':
    main()
