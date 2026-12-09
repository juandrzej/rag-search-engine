import argparse
from lib.keyword_search import InvertedIndex, build_command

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
            print(f"Inverse document frequency of '{args.term}': {ii.get_idf(args.term):.2f}")

        case 'tfidf':
            if (ii := _load_index()) is None: return
            tf_idf = ii.get_tf_idf(args.doc_id, args.term)
            print(f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}")

        case 'build':
            build_command()
        case _:
            parser.print_help()


if __name__ == '__main__':
    main()
