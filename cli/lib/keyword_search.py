import string
import pickle
import math
from collections import Counter
from nltk.stem import PorterStemmer
from lib.search_utils import load_movies, load_stopwords, PROJECT_ROOT

_PUNCT_TABLE = str.maketrans('', '', string.punctuation)

def _clean(text: str) -> str:
    return text.lower().translate(_PUNCT_TABLE)

_STOPWORDS = {_clean(sw) for sw in load_stopwords()}
_STEMMER = PorterStemmer()

def _tokens(text: str) -> list[str]:
    clean_tokens = [t for t in _clean(text).split() if t not in _STOPWORDS]
    return [_STEMMER.stem(t) for t in clean_tokens]

def _tokenize_term(term: str) -> str:
    tokens = _tokens(term)
    if len(tokens) != 1:
        raise ValueError(f"Expected a single token, got {len(tokens)}: {tokens}")
    return tokens[0]

BM25_K1 = 1.5

# def keyword_search(query: str, limit: int = 5) -> list[dict]:
#     movies: list[dict] = load_movies()
#     matches: list[dict] = []
#     query_tokens = _tokens(query)
#
#     for movie in movies:
#         if any(q in t for q in query_tokens for t in _tokens(movie['title'])):
#             matches.append(movie)
#             if len(matches) >= limit:
#                 break
#     return matches

class InvertedIndex:
    def __init__(self) -> None:
        self.index: dict[str, set[int]] = {}
        self.docmap: dict[int, dict] = {}
        self.term_frequencies: dict[int, Counter] = {}

    def __add_document(self, doc_id: int, text: str) -> None:
        tokens = _tokens(text)
        for token in tokens:
            self.index.setdefault(token, set()).add(doc_id)
        self.term_frequencies.setdefault(doc_id, Counter()).update(tokens)

    def get_documents(self, term: str) -> list[int]:
        return sorted(self.index.get(term, set()))

    def build(self) -> None:
        movies: list[dict] = load_movies()
        for movie in movies:
            self.__add_document(movie['id'], f'{movie["title"]} {movie["description"]}')
            self.docmap[movie['id']] = movie

    def save(self) -> None:
        # First make sure cache dir exists
        cache_dir = PROJECT_ROOT / 'cache'
        cache_dir.mkdir(parents=True, exist_ok=True)

        # Save those lovely pickles
        with open(cache_dir / 'index.pkl', 'wb') as f:
            pickle.dump(self.index, f)

        with open(cache_dir / 'docmap.pkl', 'wb') as f:
            pickle.dump(self.docmap, f)

        with open(cache_dir / 'term_frequencies.pkl', 'wb') as f:
            pickle.dump(self.term_frequencies, f)

    def load(self) -> None:
        cache_dir = PROJECT_ROOT / 'cache'

        with open(cache_dir / 'index.pkl', 'rb') as f:
            self.index = pickle.load(f)

        with open(cache_dir / 'docmap.pkl', 'rb') as f:
            self.docmap = pickle.load(f)

        with open(cache_dir / 'term_frequencies.pkl', 'rb') as f:
            self.term_frequencies = pickle.load(f)

    def search(self, query: str, limit: int = 5) -> list[dict]:
        if limit <= 0:
            return []
        matches: list[dict] = []
        seen: set[int] = set()

        for token in _tokens(query):
            for doc_id in self.get_documents(token):
                if doc_id in seen:
                    continue

                seen.add(doc_id)
                matches.append(self.docmap[doc_id])
                if len(matches) >= limit:
                    return matches
        return matches

    def _doc_freq(self, token: str) -> int:
        return len(self.index.get(token, set()))

    def get_tf(self, doc_id: int, term: str) -> int:
        token = _tokenize_term(term)
        return self.term_frequencies.get(doc_id, Counter())[token]

    def get_idf(self, term: str) -> float:
        token = _tokenize_term(term)
        total_doc_count = len(self.docmap)
        term_match_doc_count = self._doc_freq(token)
        return math.log((total_doc_count + 1) / (term_match_doc_count + 1))

    def get_tf_idf(self, doc_id: int, term: str) -> float:
        return self.get_tf(doc_id, term) * self.get_idf(term)

    def get_bm25_idf(self, term: str) -> float:
        token = _tokenize_term(term)
        total_doc_count = len(self.docmap)
        term_match_doc_count = self._doc_freq(token)
        return math.log((total_doc_count - term_match_doc_count + 0.5) / (term_match_doc_count + 0.5) + 1)

    def get_bm25_tf(self, doc_id: int, term: str, k1=BM25_K1) -> float:
        tf = self.get_tf(doc_id, term)
        return (tf * (k1 + 1)) / (tf + k1)


def build_command() -> InvertedIndex:
    ii = InvertedIndex()
    ii.build()
    ii.save()
    return ii

