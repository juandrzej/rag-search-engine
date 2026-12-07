import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

def load_movies() -> list[dict]:
    with open(PROJECT_ROOT / 'data' / 'movies.json', 'r') as f:
        return json.load(f)['movies']

def load_stopwords() -> list[str]:
    with open(PROJECT_ROOT / 'data' / 'stopwords.txt', 'r') as f:
        return f.read().splitlines()
