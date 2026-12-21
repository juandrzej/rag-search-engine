import argparse

from lib.search_utils import load_movies
from lib.hybrid_search import HybridSearch, normalize


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    normalize_parser = subparsers.add_parser('normalize', help='Normalize given values.')
    normalize_parser.add_argument('scores', type=float, help='Scores to be normalized', nargs='*')

    weighted_search_parser = subparsers.add_parser('weighted-search', help='Search movies using keyword and semantic weighted search.')
    weighted_search_parser.add_argument('query', type=str, help='Search query')
    weighted_search_parser.add_argument('--alpha', type=float, default=0.5, help='Alpha (weighting between keyword and semantic.)')
    weighted_search_parser.add_argument('--limit', type=int, default=5, help='Max results')

    rrf_search_parser = subparsers.add_parser('rrf-search', help='Search movies using keyword and semantic rrf search.')
    rrf_search_parser.add_argument('query', type=str, help='Search query')
    rrf_search_parser.add_argument('-k', type=int, default=60, help='K (importance of top vs bot results)')
    rrf_search_parser.add_argument('--limit', type=int, default=5, help='Max results')

    args = parser.parse_args()

    if args.command in ['weighted-search', 'rrf-search']:
        hs = HybridSearch(load_movies())


    match args.command:
        case 'normalize':
            scores = normalize(args.scores)
            for score in scores:
                print(f'* {score:.4f}')

        case 'weighted-search':
            results = hs.weighted_search(args.query, args.alpha, args.limit)
            for i, res in enumerate(results.values(), 1):
                print(f'{i}. {res["title"]}')
                print(f'    Hybrid Score: {res["hybrid_score"]:.3f}')
                print(f'    BM25: {res["kw_score"]:.3f}, Semantic: {res["sm_score"]:.3f}')
                print(f'    {res["document"]}...')

        case 'rrf-search':
            results = hs.rrf_search(args.query, args.k, args.limit)
            for i, res in enumerate(results.values(), 1):
                print(f'{i}. {res["title"]}')
                print(f'    RRF Score: {res["rrf_score"]:.3f}')
                print(f'    BM25 Rank: {res.get("kw_score", None)}, Semantic Rank: {res.get("sm_score", None)}')
                print(f'    {res["document"]}...')

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
