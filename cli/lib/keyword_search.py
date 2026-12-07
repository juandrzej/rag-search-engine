import string
from nltk.stem import PorterStemmer
from lib.search_utils import load_movies, load_stopwords

_PUNCT_TABLE = str.maketrans('', '', string.punctuation)

def _clean(text: str) -> str:
    return text.lower().translate(_PUNCT_TABLE)

def _tokens(text: str) -> list[str]:
    clean_tokens = _clean(text).split()

    if load_stopwords():
        clean_stopwords = {_clean(sw) for sw in load_stopwords()}
        clean_tokens = [t for t in clean_tokens if t not in clean_stopwords]

    stemmer = PorterStemmer()
    clean_tokens = [stemmer.stem(t) for t in clean_tokens]

    return clean_tokens

def keyword_search(query: str, limit: int = 5) -> list[dict]:
    movies: list[dict] = load_movies()
    matches: list[dict] = []
    query_tokens = _tokens(query)

    for movie in movies:
        if any(q in t for q in query_tokens for t in _tokens(movie['title'])):
            matches.append(movie)
            if len(matches) >= limit:
                break
    return matches
