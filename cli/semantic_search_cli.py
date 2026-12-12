import argparse

from lib.semantic_search import embed_query_text, embed_text, verify_embeddings, verify_model, semantic_search


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    text_parser = subparsers.add_parser('embed-text', help='Embed text.')
    text_parser.add_argument('text', type=str, help='Text to be embedded.')

    query_parser = subparsers.add_parser('embed-query', help='Embed text.')
    query_parser.add_argument('query', type=str, help='Query to be embedded.')

    subparsers.add_parser('verify', help='Verify model.')
    subparsers.add_parser('verify-embeddings', help='Verify embeddings.')

    search_parser = subparsers.add_parser('search', help='Search movies using semantic search.')
    search_parser.add_argument('query', type=str, help='Search query')
    search_parser.add_argument('--limit', type=int, default=5, help='Max results')

    args = parser.parse_args()


    match args.command:
        case 'embed-text':
            embed_text(args.text)
        case 'embed-query':
            embed_query_text(args.query)

        case 'search':
            semantic_search(args.query, args.limit)

        case 'verify':
            verify_model()
        case 'verify-embeddings':
            verify_embeddings()
        case _:
            parser.print_help()
            raise SystemExit(1)


if __name__ == "__main__":
    main()
