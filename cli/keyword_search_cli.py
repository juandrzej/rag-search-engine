import argparse
from lib.keyword_search import InvertedIndex, build_command


def main() -> None:
    parser = argparse.ArgumentParser(description='Keyword Search CLI')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    search_parser = subparsers.add_parser('search', help='Search movies using keywords')
    search_parser.add_argument('query', type=str, help='Search query')
    subparsers.add_parser('build', help='Build the inverted index and save it to disk.')

    args = parser.parse_args()

    match args.command:
        case 'search':
            ii = InvertedIndex()
            try:
                ii.load()
            except FileNotFoundError:
                print('Cached files not found. Run "build" first.')
                return
            print(f'Searching for: {args.query}')
            movies_list: list[dict] = ii.search(args.query)
            for i, movie in enumerate(movies_list, 1):
                print(f'{i}. {movie["title"]} ; {movie["id"]}')
        case 'build':
            ii = build_command()
        case _:
            parser.print_help()


if __name__ == '__main__':
    main()
