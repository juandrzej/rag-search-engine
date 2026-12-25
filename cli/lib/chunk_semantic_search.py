import re
import json
import numpy as np
from lib.semantic_search import SemanticSearch, cosine_similarity
from lib.search_utils import CACHE_DIR, load_movies

def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0:
        raise ValueError('Chunk size must be positive.')
    if not 0 <= overlap < size:
        raise ValueError('Overlap must be >= 0 and less than chunk size.')

    words = text.split()

    return [
        ' '.join(words[start:start + size])
        for start in range(0, max(len(words) - overlap, 1), size - overlap)
    ]

def semantic_chunk_text(text: str, max_size: int, overlap: int) -> list[str]:
    text = text.strip()
    if not text:
        return []

    if max_size <= 0:
        raise ValueError('Chunk max size must be positive.')
    if not 0 <= overlap < max_size:
        raise ValueError('Overlap must be >= 0 and less than chunk size.')

    sentences = re.split(r'(?<=[.!?])\s+', text)

    return [
        ' '.join(sentences[start:start + max_size])
        for start in range(0, max(len(sentences) - overlap, 1), max_size - overlap)
    ]

class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2') -> None:
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None
        self.chunk_embeddings_path = CACHE_DIR / 'chunk_embeddings.npy'
        self.chunk_metadata_path = CACHE_DIR / 'chunk_metadata.json'

    def build_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {}
        self.chunk_metadata = []
        chunks: list[str] = []
        for i, doc in enumerate(documents):
            self.document_map[doc['id']] = doc
            if not doc['description']:
                continue

            current_chunks = semantic_chunk_text(doc['description'], 4, 1)
            chunks.extend(current_chunks)
            self.chunk_metadata.extend(
                [
                    {
                        'movie_idx': i,
                        'chunk_idx': j,
                        'total_chunks': len(current_chunks)
                    }
                    for j in range(len(current_chunks))
                ]
           )

        self.chunk_embeddings = self.model.encode(chunks, show_progress_bar=True)

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(self.chunk_embeddings_path, self.chunk_embeddings)
        with open(self.chunk_metadata_path, 'w') as f:
            json.dump({'chunks': self.chunk_metadata, 'total_chunks': len(chunks)}, f, indent=2)

        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        if self.chunk_embeddings_path.exists() and self.chunk_metadata_path.exists():
            self.chunk_embeddings = np.load(self.chunk_embeddings_path)
            with open(self.chunk_metadata_path, 'r') as f:
                self.chunk_metadata = json.load(f)['chunks']

            self.documents = documents
            self.document_map = {}
            for doc in documents:
                self.document_map[doc['id']] = doc
            return self.chunk_embeddings

        return self.build_chunk_embeddings(documents)

    def search_chunks(self, query: str, limit: int = 10):
        if self.chunk_embeddings is None or self.documents is None:
            raise ValueError('No chunk embeddings loaded. Call `load_or_create_chunk_embeddings` first.')

        query_embedding = self.generate_embedding(query)

        scores = [
            {
                'chunk_idx': meta['chunk_idx'],
                'movie_idx': meta['movie_idx'],
                'score': cosine_similarity(query_embedding, emb)
            }
            for emb, meta in zip(self.chunk_embeddings, self.chunk_metadata)
        ]

        best_chunks = {}
        for score in scores:
            current_id = score['movie_idx']
            current_score = score['score']
            if (current_id not in best_chunks) or (current_score > best_chunks[current_id]):
                best_chunks[current_id] = current_score
        best_chunks = dict(sorted(best_chunks.items(), key=lambda item: item[1], reverse=True)[:limit])

        return [
                {
                'id': self.documents[id]['id'],
                'title': self.documents[id]['title'],
                'description': self.documents[id]['description'][:100],
                'document': self.documents[id],
                'score': round(score, 3),
            }
            for id, score in best_chunks.items()
        ]

def embed_chunks():
    css = ChunkedSemanticSearch()
    movies =  load_movies()
    embeds = css.load_or_create_chunk_embeddings(movies)
    return embeds

def chunked_semantic_search(query: str, limit: int) -> None:
    css = ChunkedSemanticSearch()
    movies = load_movies()
    css.load_or_create_chunk_embeddings(movies)
    results = css.search_chunks(query, limit)

    for i, res in enumerate(results, 1):
        title = res['title']
        score = res['score']
        description = res['description']

        print(f"\n{i}. {title} (score: {score:.4f})")
        print(f"   {description}...")
