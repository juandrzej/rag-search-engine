import argparse
from lib.keyword_search import InvertedIndex, build_command, BM25_K1, BM25_B

def _load_index() -> InvertedIndex | None:
    ii = InvertedIndex()
    try:
        ii.load()
    except FileNotFoundError:
        print('Cached files not found. Run "build" first.')
        return None
    return ii

def main() -> None:
    parser = argparse.ArgumentParser(description='Keyword Search CLI')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    search_parser = subparsers.add_parser('search', help='Search movies using keywords')
    search_parser.add_argument('query', type=str, help='Search query')

    tf_parser = subparsers.add_parser('tf', help='Search terms frequency')
    tf_parser.add_argument('doc_id', type=int, help='TF doc_id')
    tf_parser.add_argument('term', type=str, help='TF term')

    idf_parser = subparsers.add_parser('idf', help='Search terms IDF')
    idf_parser.add_argument('term', type=str, help='IDF term')

    tfidf_parser = subparsers.add_parser('tfidf', help='Search terms TF-IDF')
    tfidf_parser.add_argument('doc_id', type=int, help='TF-IDF doc_id')
    tfidf_parser.add_argument('term', type=str, help='TF-IDF term')

    bm25_idf_parser = subparsers.add_parser('bm25idf', help='Get BM25 IDF score for a given term')
    bm25_idf_parser.add_argument('term', type=str, help='Term to get BM25 IDF score for')

    bm25_tf_parser = subparsers.add_parser('bm25tf', help='Get BM25 TF score for a given document ID and term')
    bm25_tf_parser.add_argument('doc_id', type=int, help='Document ID')
    bm25_tf_parser.add_argument('term', type=str, help='Term to get BM25 TF score for')
    bm25_tf_parser.add_argument('k1', type=float, nargs='?', default=BM25_K1, help='Tunable BM25 K1 parameter')
    bm25_tf_parser.add_argument('b', type=float, nargs='?', default=BM25_B, help='Tunable BM25 b parameter')

    bm25search_parser = subparsers.add_parser('bm25search', help='Search movies using full BM25 scoring')
    bm25search_parser.add_argument('query', type=str, help='Search query')
    bm25search_parser.add_argument('--limit', type=int, default=5, help='Max results')

    subparsers.add_parser('build', help='Build the inverted index and save it to disk.')

    args = parser.parse_args()

    match args.command:
        case 'search':
            if (ii := _load_index()) is None: return

            print(f'Searching for: {args.query}')
            movies_list: list[dict] = ii.search(args.query)
            for i, movie in enumerate(movies_list, 1):
                print(f'{i}. {movie["title"]} ; {movie["id"]}')

        case 'tf':
            if (ii := _load_index()) is None: return
            print(ii.get_tf(args.doc_id, args.term))

        case 'idf':
            if (ii := _load_index()) is None: return
            idf = ii.get_idf(args.term)
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")

        case 'tfidf':
            if (ii := _load_index()) is None: return
            tf_idf = ii.get_tf_idf(args.doc_id, args.term)
            print(f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}")

        case 'bm25idf':
            if (ii := _load_index()) is None: return
            bm25idf = ii.get_bm25_idf(args.term)
            print(f"BM25 IDF score of '{args.term}': {bm25idf:.2f}")

        case 'bm25tf':
            if (ii := _load_index()) is None: return
            bm25tf = ii.get_bm25_tf(args.doc_id, args.term, k1=args.k1, b=args.b)
            print(f"BM25 TF score of '{args.term}' in document '{args.doc_id}': {bm25tf:.2f}")

        case 'bm25search':
            if (ii := _load_index()) is None: return

            print(f'Searching for: {args.query}')
            movies_scores: list[tuple[int, float]] = ii.bm25_search(args.query, args.limit)
            for i, (doc_id, score) in enumerate(movies_scores, 1):
                print(f'{i}. ({doc_id}) {ii.docmap[doc_id]["title"]} - Score: {score:.2f}')
        case 'build':
            build_command()
        case _:
            parser.print_help()


if __name__ == '__main__':
    main()
