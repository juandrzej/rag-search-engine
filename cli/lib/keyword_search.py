import string
import pickle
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

    def __add_document(self, doc_id, text) -> None:
        tokens = _tokens(text)
        for token in tokens:
            self.index.setdefault(token, set()).add(doc_id)

    def get_documents(self, term) -> list[int]:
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

    def load(self) -> None:
        cache_dir = PROJECT_ROOT / 'cache'

        with open(cache_dir / 'index.pkl', 'rb') as f:
            self.index = pickle.load(f)

        with open(cache_dir / 'docmap.pkl', 'rb') as f:
            self.docmap = pickle.load(f)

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




def build_command() -> InvertedIndex:
    ii = InvertedIndex()
    ii.build()
    ii.save()
    return ii

