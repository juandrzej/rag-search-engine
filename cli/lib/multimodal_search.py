import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

from lib.search_utils import load_movies
from lib.semantic_search import cosine_similarity

class MultimodalSearch:
    def __init__(self, documents: list, model_name: str = 'clip-ViT-B-32') -> None:
        self.model = SentenceTransformer(model_name)
        self.documents = documents
        self.texts = [f"{doc['title']}: {doc['description']}" for doc in documents]
        self.text_embeddings = self.model.encode(self.texts, show_progress_bar=True)

    def embed_image(self, path: str) -> np.ndarray:
        image = Image.open(path)
        return self.model.encode([image])[0]

    def search_with_image(self, path: str) -> list[dict]:
        """Returns list of matched movies as a list.
        Each lines has 'score', 'id', 'title' and 'description'."""
        img_embd = self.embed_image(path)
        scores = [
            (cosine_similarity(img_embd, emb), doc)
            for emb, doc in zip(self.text_embeddings, self.documents)
        ]
        scores.sort(key=lambda item: item[0], reverse=True)
        return [
            {'score': score, 'id': doc['id'], 'title': doc['title'], 'description': doc['description']}
            for score, doc in scores[:5]
        ]

def verify_image_embedding(path: str) -> None:
    ms = MultimodalSearch(load_movies())
    embedding = ms.embed_image(path)
    print(f'Embedding shape: {embedding.shape[0]} dimensions')

def image_search_command(path: str) -> list[dict]:
    """Returns list of matched movies as a list.
    Each lines has 'score', 'id', 'title' and 'description'."""
    ms = MultimodalSearch(load_movies())
    return ms.search_with_image(path)

