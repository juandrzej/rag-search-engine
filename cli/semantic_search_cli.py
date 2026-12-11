import argparse

from lib.semantic_search import embed_text, verify_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    embed_parser = subparsers.add_parser('embed-text', help='Embed text.')
    embed_parser.add_argument('text', type=str, help='Text to be embedded.')

    subparsers.add_parser('verify', help='Verify model.')

    args = parser.parse_args()


    match args.command:
        case 'embed-text':
            embed_text(args.text)
        case 'verify':
            verify_model()
        case _:
            parser.print_help()
            raise SystemExit(1)


if __name__ == "__main__":
    main()
