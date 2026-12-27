import string
import pickle
import math
import logging
from collections import Counter, defaultdict
from nltk.stem import PorterStemmer
from lib.search_utils import load_movies, load_stopwords, CACHE_DIR, BM25_B, BM25_K1

log = logging.getLogger('keyword')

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

CACHE_FILES = {
    "index.pkl": "index",
    "docmap.pkl": "docmap",
    "term_frequencies.pkl": "term_frequencies",
    "doc_lengths.pkl": "doc_lengths",
}

class InvertedIndex:
    def __init__(self) -> None:
        self.index: dict[str, set[int]] = {}
        self.docmap: dict[int, dict] = {}
        self.term_frequencies: dict[int, Counter] = {}
        self.doc_lengths: dict = {}
        self.index_path = CACHE_DIR / 'index.pkl'
        self.docmap_path = CACHE_DIR / 'docmap.pkl'
        self.term_frequencies_path = CACHE_DIR / 'term_frequencies.pkl'
        self.doc_lengths_path = CACHE_DIR / 'doc_lengths.pkl'

    def __add_document(self, doc_id: int, text: str) -> None:
        tokens = _tokens(text)
        for token in tokens:
            self.index.setdefault(token, set()).add(doc_id)
        self.term_frequencies.setdefault(doc_id, Counter()).update(tokens)
        self.doc_lengths[doc_id] = len(tokens)

    def get_documents(self, term: str) -> list[int]:
        return sorted(self.index.get(term, set()))

    def build(self) -> None:
        movies: list[dict] = load_movies()
        for movie in movies:
            self.__add_document(movie['id'], f'{movie["title"]} {movie["description"]}')
            self.docmap[movie['id']] = movie

    def save(self) -> None:
        # First make sure cache dir exists
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

        for filename, attr in CACHE_FILES.items():
            with open(CACHE_DIR / filename, 'wb') as f:
                pickle.dump(getattr(self, attr), f)

    def load(self) -> None:
        for filename, attr in CACHE_FILES.items():
            with open(CACHE_DIR / filename, 'rb') as f:
                setattr(self, attr, pickle.load(f))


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

    def __get_tf(self, doc_id: int, term: str) -> int:
        # ALREADY TOKENIZED VERSION
        return self.term_frequencies.get(doc_id, Counter())[term]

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

    def __get_bm25_idf(self, term: str) -> float:
        # ALREADY TOKENIZED VERSION
        total_doc_count = len(self.docmap)
        term_match_doc_count = self._doc_freq(term)
        return math.log((total_doc_count - term_match_doc_count + 0.5) / (term_match_doc_count + 0.5) + 1)

    def __get_avg_doc_length(self) -> float:
        if len(self.doc_lengths) == 0:
            return 0.0
        return sum(self.doc_lengths.values()) / len(self.doc_lengths)

    def get_bm25_tf(self, doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B) -> float:
        tf = self.get_tf(doc_id, term)
        if self.__get_avg_doc_length() > 0:
            length_norm = 1 - b + b * (self.doc_lengths.get(doc_id, 0) / self.__get_avg_doc_length())
        else:
            length_norm = 1
        return (tf * (k1 + 1)) / (tf + k1 * length_norm)

    def __get_bm25_tf(self, doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B) -> float:
        # ALREADY TOKENIZED VERSION
        tf = self.__get_tf(doc_id, term)
        if self.__get_avg_doc_length() > 0:
            length_norm = 1 - b + b * (self.doc_lengths.get(doc_id, 0) / self.__get_avg_doc_length())
        else:
            length_norm = 1
        return (tf * (k1 + 1)) / (tf + k1 * length_norm)

    def bm25(self, doc_id: int, term: str) -> float:
        return self.__get_bm25_tf(doc_id, term) * self.__get_bm25_idf(term)

    def bm25_search(self, query: str, limit: int = 5) -> list[tuple[int, float]]:
        query_tokens = _tokens(query)
        log.debug('query after tokenization: %r', query_tokens)
        scores: dict[int, float] = defaultdict(float)
        for token in query_tokens:
            index = self.index.get(token, set())
            for doc_id in index:
                scores[doc_id] += self.bm25(doc_id, token)
        return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit]



def build_command() -> InvertedIndex:
    ii = InvertedIndex()
    ii.build()
    ii.save()
    return ii

