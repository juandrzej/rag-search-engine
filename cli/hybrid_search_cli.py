import argparse
import logging

from lib.search_utils import load_movies
from lib.hybrid_search import HybridSearch, normalize
from lib.query_enhancement import enhance_query, llm_eval, rerank

def main() -> None:
    parser = argparse.ArgumentParser(description='Hybrid Search CLI')
    parser.add_argument('--debug', action='store_true')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    normalize_parser = subparsers.add_parser('normalize', help='Normalize given values.')
    normalize_parser.add_argument('scores', type=float, help='Scores to be normalized', nargs='*')

    weighted_parser = subparsers.add_parser('weighted-search', help='Search movies using keyword and semantic weighted search.')
    weighted_parser.add_argument('query', type=str, help='Search query')
    weighted_parser.add_argument('--alpha', type=float, default=0.5, help='Alpha (weighting between keyword and semantic.)')
    weighted_parser.add_argument('--limit', type=int, default=5, help='Max results')

    rrf_parser = subparsers.add_parser('rrf-search', help='Search movies using keyword and semantic rrf search.')
    rrf_parser.add_argument('query', type=str, help='Search query')
    rrf_parser.add_argument('-k', type=int, default=60, help='K (importance of top vs bot results)')
    rrf_parser.add_argument('--limit', type=int, default=5, help='Max results')
    rrf_parser.add_argument('--enhance', type=str, choices=['spell', 'rewrite', 'expand'], help='Query enhancement method')
    rrf_parser.add_argument('--rerank-method', type=str, choices=['individual', 'batch', 'cross_encoder'], help='Reranking method')
    rrf_parser.add_argument('--evaluate', action='store_true')

    args = parser.parse_args()
    logging.basicConfig(format='%(name)s: %(message)s')
    log = logging.getLogger('rag')
    if args.debug:
        log.setLevel(logging.DEBUG)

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
                print(f'    {res["description"]}...')

        case 'rrf-search':
            query = args.query
            log.debug('query: %r', query)
            if args.enhance:
                query = enhance_query(args.query, args.enhance)
                log.debug('query: %r', query)
                print(f"Enhanced query ({args.enhance}): '{args.query}' -> '{query}'\n")

            if args.rerank_method:
                results = hs.rrf_search(query, args.k, args.limit * 5)
                log.debug('rrf results: %s', [r['title'] for r in results.values()])
                print(f'Re-ranking top {args.limit} results using {args.rerank_method} method...')
                results = rerank(query, args.rerank_method, results, args.limit)
                log.debug('rerank results: %s', [r['title'] for r in results.values()])
            else:
                results = hs.rrf_search(query, args.k, args.limit)
                log.debug('rrf results: %s', [r['title'] for r in results.values()])

            print(f"Reciprocal Rank Fusion Results for '{args.query}' (k={args.k}):")
            for i, res in enumerate(results.values(), 1):
                print(f'{i}. {res["title"]}')
                if 'rerank_score' in res:
                    if args.rerank_method == 'individual':
                        print(f'    Re-rank Score: {res["rerank_score"]:.3f}/10')
                    elif args.rerank_method == 'batch':
                        print(f'    Re-rank Rank: {res["rerank_score"]}')
                    else:
                        print(f'    Cross Encoder Score: {res["rerank_score"]:.3f}')
                print(f'    RRF Score: {res["rrf_score"]:.3f}')
                print(f'    BM25 Rank: {res.get("kw_score", None)}, Semantic Rank: {res.get("sm_score", None)}')
                print(f'    {res["description"]}...')

                if args.evaluate:
                    results = llm_eval(query, results)
                    for i, res in enumerate(results.values(), 1):
                        print(f'{i}. {res["title"]}: {res["eval_score"]}')
                    

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
