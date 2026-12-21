import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / 'cache'
BM25_K1 = 1.5
BM25_B = 0.75

def load_movies() -> list[dict]:
    with open(PROJECT_ROOT / 'data' / 'movies.json', 'r') as f:
        return json.load(f)['movies']

def load_stopwords() -> list[str]:
    with open(PROJECT_ROOT / 'data' / 'stopwords.txt', 'r') as f:
        return f.read().splitlines()
