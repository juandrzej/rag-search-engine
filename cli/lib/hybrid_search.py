from lib.keyword_search import InvertedIndex
from lib.chunk_semantic_search import ChunkedSemanticSearch

class HybridSearch:
    def __init__(self, documents: list[dict]) -> None:
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not self.idx.index_path.exists():
            self.idx.build()
            self.idx.save()
        self.idx.load()

    def _bm25_search(self, query: str, limit: int) -> list[tuple[int, float]]:
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query: str, alpha: float, limit: int = 5) -> dict:
        # keyword scores is a list of tuple: doc_id, score
        kw_scores = self._bm25_search(query, limit*500)
        kw_normalized_scores = normalize([s[1] for s in kw_scores])
        results = {
                s[0]: {
                    'kw_score': n
                }
            for s, n in zip(kw_scores, kw_normalized_scores)
        }

        # semantic scores is a list of dicts: id, title document, score
        sm_scores = self.semantic_search.search_chunks(query, limit*500)
        sm_normalized_scores = normalize([s['score'] for s in sm_scores])
        for sm_score, sm_n_score in zip(sm_scores, sm_normalized_scores):
            if sm_score['id'] not in results:
                results[sm_score['id']] = {}
            results[sm_score['id']]['sm_score'] = sm_n_score

        for doc_id, res in results.items():
            doc = self.idx.docmap[doc_id]
            res['title'] = doc['title']
            res['description'] = doc['description'][:100]
            res['document'] = doc

        for res in results:
            current_res = results[res]
            current_res['hybrid_score'] = hybrid_score(current_res.get('kw_score', 0), current_res.get('sm_score', 0), alpha)

        return dict(sorted(results.items(), key=lambda item: item[1]['hybrid_score'], reverse=True)[:limit])



    def rrf_search(self, query: str, k: int, limit: int = 10) -> dict:
        # keyword scores is a list of tuple: doc_id, score
        kw_scores = self._bm25_search(query, limit*500)
        # semantic scores is a list of dicts: id, title document, score
        sm_scores = self.semantic_search.search_chunks(query, limit*500)

        results = {
            kw[0] : {'kw_score': i}
            for i, kw in enumerate(kw_scores, 1)
        }
        for i, sm in enumerate(sm_scores, 1):
            id = sm['id']
            if id not in results:
                results[id] = {}
            results[id]['sm_score'] = i

        for doc_id, res in results.items():
            doc = self.idx.docmap[doc_id]
            res['title'] = doc['title']
            res['description'] = doc['description'][:100]
            res['document'] = doc

        for res in results:
            current_res = results[res]
            current_res['rrf_score'] = rrf_score(current_res.get('kw_score', 10000), k) + rrf_score(current_res.get('sm_score', 10000), k)

        return dict(sorted(results.items(), key=lambda item: item[1]['rrf_score'], reverse=True)[:limit])

def normalize(scores: list) -> list:
    if not scores:
        return []

    min_score, max_score = min(scores), max(scores)
    if min_score == max_score:
        return [1.0] * len(scores)

    return [(score - min_score) / (max_score - min_score) for score in scores]

def hybrid_score(bm25_score: float, semantic_score: float, alpha: float = 0.5) -> float:
    return alpha * bm25_score + (1 - alpha) * semantic_score

def rrf_score(rank: int, k: int = 60) -> float:
    return 1 / (k + rank)
