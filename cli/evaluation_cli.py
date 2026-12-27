import argparse
import json

from lib.search_utils import DATA_DIR, load_movies
from lib.hybrid_search import HybridSearch

def precision_at_k(retrieved: list[str], relevant: list[str]) -> float:
    if not retrieved:
        return 0.0
    return len(set(retrieved).intersection(set(relevant))) / len(set(retrieved))

def recall_at_k(retrieved: list[str], relevant: list[str]) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved).intersection(set(relevant))) / len(set(relevant))

def f1_score(precision: float, recall: float) -> float:
    if not precision or not recall:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)

def main() -> None:
    parser = argparse.ArgumentParser(description='Search Evaluation CLI')
    parser.add_argument(
        '--limit',
        type=int,
        default=5,
        help='Number of results to evaluate (k for precision@k, recall@k)',
    )

    args = parser.parse_args()
    limit = args.limit

    # run evaluation logic here
    with open(DATA_DIR / 'golden_dataset.json', 'r') as f:
        test_cases = json.load(f)['test_cases']

    hs = HybridSearch(load_movies())

    print(f'k={limit}\n')
    for case in test_cases:
        query = case['query']
        relevant = case['relevant_docs']

        rrf_results = hs.rrf_search(query, 60, limit)
        retrieved = [res.get('title', '') for res in rrf_results.values()]
        precision = precision_at_k(retrieved, relevant)
        recall = recall_at_k(retrieved, relevant)
        curr_f1_score = f1_score(precision, recall)

        print(f' - Query: {query}')
        print(f'   - Precision@{limit}: {precision:.4f}')
        print(f'   - Recall@{limit}: {recall:.4f}')
        print(f'   - F1 Score: {curr_f1_score:.4f}')
        print(f'   - Retrieved: {", ".join(retrieved)}')
        print(f'   - Relevant: {", ".join(relevant)}\n')

if __name__ == '__main__':
    main()
