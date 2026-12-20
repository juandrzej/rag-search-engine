import numpy as np
from sentence_transformers import SentenceTransformer
from lib.search_utils import PROJECT_ROOT, load_movies

CACHE_DIR = PROJECT_ROOT / 'cache'

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)

class SemanticSearch:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2') -> None:
        self.model = SentenceTransformer(model_name)
        self.embeddings = None
        self.embeddings_path = CACHE_DIR / 'movie_embeddings.npy'
        self.documents = None
        self.document_map = None

    def generate_embedding(self, text: str) -> np.ndarray:
        if not text.strip():
            raise ValueError('Text must not be empty or whitespace.')
        return self.model.encode([text])[0]

    def build_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {}
        movies = []
        for doc in documents:
            self.document_map[doc['id']] = doc
            movies.append(f'{doc["title"]}: {doc["description"]}')
        self.embeddings = self.model.encode(movies, show_progress_bar=True)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(self.embeddings_path, self.embeddings)
        return self.embeddings

    def load_or_create_embeddings(self, documents: list[dict]) -> np.ndarray:
        if self.embeddings_path.exists():
            self.embeddings = np.load(self.embeddings_path)

            if len(self.embeddings) == len(documents):
                self.documents = documents
                self.document_map = {}
                for doc in documents:
                    self.document_map[doc['id']] = doc
                return self.embeddings

        return self.build_embeddings(documents)

    def search(self, query: str, limit: int) -> list[dict]:
        if self.embeddings is None or self.documents is None:
            raise ValueError('No embeddings loaded. Call `load_or_create_embeddings` first.')

        query_embedding = self.generate_embedding(query)
        scores = [
            (cosine_similarity(query_embedding, emb), doc)
            for emb, doc in zip(self.embeddings, self.documents)
        ]
        scores.sort(key=lambda item: item[0], reverse=True)

        return [
            {'score': score, 'title': doc['title'], 'description': doc['description']}
            for score, doc in scores[:limit]
        ]


def verify_model() -> None:
    model = SemanticSearch().model
    print(f'Model loaded: {model}')
    print(f'Max sequence length: {model.max_seq_length}')

def verify_embeddings() -> None:
    ss = SemanticSearch()
    movies = load_movies()
    embeddings = ss.load_or_create_embeddings(movies)
    documents = ss.documents

    print(f"Number of docs:   {len(documents)}")
    print(f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions")

def embed_text(text: str) -> None:
    ss = SemanticSearch()
    embedding = ss.generate_embedding(text)
    print(f'Text: {text}')
    print(f'First 3 dimensions: {embedding[:3]}')
    print(f'Dimensions: {embedding.shape[0]}')

def embed_query_text(query: str) -> None:
    ss = SemanticSearch()
    embedding = ss.generate_embedding(query)

    print(f"Query: {query}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Shape: {embedding.shape}")

def semantic_search(query: str, limit: int) -> None:
    ss = SemanticSearch()
    movies = load_movies()
    ss.load_or_create_embeddings(movies)
    results = ss.search(query, limit)

    for i, res in enumerate(results, 1):
        desc = res['description']
        desc = desc if len(desc) <= 100 else desc[:100] + '...'
        print(f'{i}. {res["title"]} (score: {res["score"]:.4f})')
        print(f'    {desc}\n')
