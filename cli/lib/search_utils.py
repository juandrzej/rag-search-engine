import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / 'cache'
DATA_DIR = PROJECT_ROOT / 'data'
BM25_K1 = 1.5
BM25_B = 0.75

def load_movies() -> list[dict]:
    with open(DATA_DIR / 'movies.json', 'r') as f:
        return json.load(f)['movies']

def load_stopwords() -> list[str]:
    with open(DATA_DIR / 'stopwords.txt', 'r') as f:
        return f.read().splitlines()
