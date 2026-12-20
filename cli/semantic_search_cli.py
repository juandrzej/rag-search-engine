import argparse

from lib.semantic_search import embed_query_text, embed_text, verify_embeddings, verify_model, semantic_search
from lib.chunk_semantic_search import chunk_text, chunked_semantic_search, embed_chunks, semantic_chunk_text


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

    chunk_parser = subparsers.add_parser('chunk', help='Chunk given text into smaller pieces.')
    chunk_parser.add_argument('text', type=str, help='Text to chunk.')
    chunk_parser.add_argument('--chunk-size', type=int, default=200, help='Chunk size in words.')
    chunk_parser.add_argument('--overlap', type=int, default=40, help='Chunk overlap size in words.')

    semantic_chunk_parser = subparsers.add_parser('semantic-chunk', help='Chunk semantically given text into smaller pieces.')
    semantic_chunk_parser.add_argument('text', type=str, help='Text to chunk.')
    semantic_chunk_parser.add_argument('--max-chunk-size', type=int, default=4, help='Max chunk size in sentences.')
    semantic_chunk_parser.add_argument('--overlap', type=int, default=0, help='Chunk overlap size in sentences.')

    subparsers.add_parser('embed-chunks', help='Create chunk embeddings.')

    search_chunked_parser = subparsers.add_parser('search-chunked', help='Search movies using chunked semantic search.')
    search_chunked_parser.add_argument('query', type=str, help='Search query')
    search_chunked_parser.add_argument('--limit', type=int, default=5, help='Max results')

    args = parser.parse_args()


    match args.command:
        case 'embed-text':
            embed_text(args.text)
        case 'embed-query':
            embed_query_text(args.query)

        case 'search':
            semantic_search(args.query, args.limit)

        case 'chunk':
            chunks = chunk_text(args.text, args.chunk_size, args.overlap)
            print(f'Chunking {len(args.text)} characters')
            for i, chunk in enumerate(chunks, 1):
                print(f'{i}. {chunk}')

        case 'semantic-chunk':
            chunks = semantic_chunk_text(args.text, args.max_chunk_size, args.overlap)
            print(f'Semantically chunking {len(args.text)} characters')
            for i, chunk in enumerate(chunks, 1):
                print(f'{i}. {chunk}')

        case 'embed-chunks':
            embeds = embed_chunks()
            print(f"Generated {len(embeds)} chunked embeddings")

        case 'search-chunked':
            chunked_semantic_search(args.query, args.limit)

        case 'verify':
            verify_model()
        case 'verify-embeddings':
            verify_embeddings()
        case _:
            parser.print_help()
            raise SystemExit(1)


if __name__ == "__main__":
    main()
