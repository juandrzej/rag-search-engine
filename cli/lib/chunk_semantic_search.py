import re
import json
import numpy as np
from lib.semantic_search import SemanticSearch
from lib.search_utils import PROJECT_ROOT, load_movies

CACHE_DIR = PROJECT_ROOT / 'cache'

def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0:
        raise ValueError("Chunk size must be positive.")
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be >= 0 and less than chunk size.")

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
        raise ValueError("Chunk max size must be positive.")
    if not 0 <= overlap < max_size:
        raise ValueError("Overlap must be >= 0 and less than chunk size.")

    sentences = re.split(r'(?<=[.!?])\s+', text)

    return [
        ' '.join(sentences[start:start + max_size])
        for start in range(0, max(len(sentences) - overlap, 1), max_size - overlap)
    ]

class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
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
            json.dump({"chunks": self.chunk_metadata, "total_chunks": len(chunks)}, f, indent=2)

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

def embed_chunks():
    movies =  load_movies()
    css = ChunkedSemanticSearch()
    embeds = css.load_or_create_chunk_embeddings(movies)
    return embeds
