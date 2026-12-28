import argparse

from lib.multimodal_search import image_search_command, verify_image_embedding

def main() -> None:
    parser = argparse.ArgumentParser(description='Multimodal Search CLI')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    verify_img_parser = subparsers.add_parser('verify-image-embedding', help='Verify image embedding')
    verify_img_parser.add_argument('path', type=str, help='Path to image')

    search_img_parser = subparsers.add_parser('image-search', help='Search image')
    search_img_parser.add_argument('path', type=str, help='Path to image')

    args = parser.parse_args()


    match args.command:
        case 'verify-image-embedding':
            verify_image_embedding(args.path)

        case 'image-search':
            results = image_search_command(args.path)
            for i, res in enumerate(results, 1):
                print(f'{i}. {res["title"]} (similarity: {res["score"]:.3f})')
                print(f'    {res["description"][:100]} ...')

        case _:
            parser.print_help()


if __name__ == '__main__':
    main()

