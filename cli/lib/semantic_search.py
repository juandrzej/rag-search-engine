import numpy as np
from sentence_transformers import SentenceTransformer

class SemanticSearch:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2') -> None:
        self.model = SentenceTransformer(model_name)

    def generate_embedding(self, text: str) -> np.ndarray:
        if not text.strip():
            raise ValueError('Text must not be empty or whitespace.')
        return self.model.encode([text])[0]


def verify_model() -> None:
    model = SemanticSearch().model
    print(f'Model loaded: {model}')
    print(f'Max sequence length: {model.max_seq_length}')

def embed_text(text: str):
    ss = SemanticSearch()
    embedding = ss.generate_embedding(text)
    print(f'Text: {text}')
    print(f'First 3 dimensions: {embedding[:3]}')
    print(f'Dimensions: {embedding.shape[0]}')
