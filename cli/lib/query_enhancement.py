import os
import json
from time import sleep
from functools import cache
from textwrap import dedent
from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from sentence_transformers import CrossEncoder

@cache
def get_client() -> OpenAI:
    load_dotenv()
    api_key = os.environ.get('OPENROUTER_API_KEY')
    if not api_key:
        raise RuntimeError('OPENROUTER_API_KEY environment variable not set')

    return OpenAI(base_url='https://openrouter.ai/api/v1', api_key=api_key)



def enhance_query(query: str, enhancement: str) -> str:
    client = get_client()

    match enhancement:
        case 'spell':
            content = f"""\
            Fix any spelling errors in the user-provided movie search query below.
            Correct only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.
            Preserve punctuation and capitalization unless a change is required for a typo fix.
            If there are no spelling errors, or if you're unsure, output the original query unchanged.
            Output only the final query text, nothing else.
            User query: "{query}"
            """
        case 'rewrite':
            content = f"""\
            Rewrite the user-provided movie search query below to be more specific and searchable.

            Consider:
            - Common movie knowledge (famous actors, popular films)
            - Genre conventions (horror = scary, animation = cartoon)
            - Keep the rewritten query concise (under 10 words)
            - It should be a Google-style search query, specific enough to yield relevant results
            - Don't use boolean logic

            Examples:
            - "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
            - "movie about bear in london with marmalade" -> "Paddington London marmalade"
            - "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

            If you cannot improve the query, output the original unchanged.
            Output only the rewritten query text, nothing else.

            User query: "{query}"
            """

        case 'expand':
            content = f"""\
            Expand the user-provided movie search query below with related terms.

            Add synonyms and related concepts that might appear in movie descriptions.
            Keep expansions relevant and focused.
            Output only the additional terms; they will be appended to the original query.

            Examples:
            - "scary bear movie" -> "horror grizzly terrifying film"
            - "action movie with bear" -> "thriller chase fight adventure"
            - "comedy with bear" -> "funny humor lighthearted"

            User query: "{query}"
            """

        case _:
            raise ValueError(f'Unknown enhancement method: {enhancement}')

    messages: list[ChatCompletionMessageParam] = [{'role': 'user', 'content': dedent(content)}]
    response = client.chat.completions.create(model='openrouter/free', messages=messages)
    output = (response.choices[0].message.content or '').strip().strip('"')
    return f'{query} {output}'.strip() if enhancement == 'expand' else output or query


def rerank(query: str, method: str, results: dict, limit: int) -> dict:
    match method:
        case 'individual':
            client = get_client()
            for result in results.values():
                doc = result['document']
                content = f"""\
                Rate how well this movie matches the search query.

                Query: "{query}"
                Movie: {doc.get("title", "")} - {doc.get("description", "")}

                Consider:
                - Direct relevance to query
                - User intent (what they're looking for)
                - Content appropriateness

                Rate 0-10 (10 = perfect match).
                Output ONLY the number in your response, no other text or explanation.

                Score:"""

                messages: list[ChatCompletionMessageParam] = [{'role': 'user', 'content': dedent(content)}]
                response = client.chat.completions.create(model='openrouter/free', messages=messages)
                corrected = (response.choices[0].message.content or query).strip().strip('"')
                try:
                    corrected = float(corrected)
                except ValueError:
                    corrected = 0.0

                result['rerank_score'] = corrected
                sleep(3)

            return dict(sorted(results.items(), key=lambda item: item[1]['rerank_score'], reverse=True)[:limit])


        case 'batch':
            client = get_client()
            doc_list_str = "\n".join(
                f"ID: {r['document']['id']} | {r['title']}: {r['document']['description'][:300]}"
                for r in results.values()
            )

            content = f"""\
            Rank the movies listed below by relevance to the following search query.

            Query: "{query}"

            Movies:
            {doc_list_str}

            Return the movie IDs in order of relevance, best match first.

            Your response must be a raw JSON array of integers.
            Do not wrap the JSON in Markdown. Do not use a ```json code block.
            Do not include any explanatory text.

            For example:
            [75, 12, 34, 2, 1]

            Ranking:"""

            messages: list[ChatCompletionMessageParam] = [{'role': 'user', 'content': dedent(content)}]
            response = client.chat.completions.create(model='openrouter/free', messages=messages)
            try:
                reranked_ids = json.loads(response.choices[0].message.content or '[]')
            except json.JSONDecodeError:
                reranked_ids = []

            for i, doc_id in enumerate(reranked_ids, 1):
                if doc_id in results:
                    results[doc_id]['rerank_score'] = i

            fallback = len(results) + 1
            return dict(sorted(results.items(), key=lambda item: item[1].get('rerank_score', fallback), reverse=False)[:limit])


        case 'cross_encoder':
            pairs = []
            for res in results.values():
                doc = res.get("document", {})
                pairs.append([query, f'{doc.get("title", "")} - {doc.get("description", "")}'])

            cross_encoder = CrossEncoder('cross-encoder/ms-marco-TinyBERT-L2-v2')
            scores = cross_encoder.predict(pairs)
            for score, res in zip(scores, results.values()):
                res['rerank_score'] = float(score)

            return dict(sorted(results.items(), key=lambda item: item[1].get('rerank_score', 0.0), reverse=True)[:limit])


        case _:
            raise ValueError(f'Unknown rerank method: {method}')

def llm_eval(query: str, results: dict) -> dict:
    if not results or not query:
        return results

    client = get_client()
    formatted_results = [
        f"- Title: {r['title']}\n - Description: {r['document']['description'][:300]}\n"
        for r in results.values()
    ]

    content = f"""\n
    Rate how relevant each result is to this query on a 0-3 scale:

    Query: "{query}"

    Results:
    {chr(10).join(formatted_results)}

    Scale:
    - 3: Highly relevant
    - 2: Relevant
    - 1: Marginally relevant
    - 0: Not relevant

    Do NOT give any numbers other than 0, 1, 2, or 3.

    Return ONLY the scores in the same order you were given the documents. Return a valid JSON list, nothing else. For example:

    [2, 0, 3, 2, 0, 1]"""

    messages: list[ChatCompletionMessageParam] = [{'role': 'user', 'content': dedent(content)}]
    response = client.chat.completions.create(model='openrouter/free', messages=messages)
    try:
        scores = json.loads(response.choices[0].message.content or '')
    except json.JSONDecodeError as exc:
        raise ValueError('Evaluator did not return valid JSON') from exc

    if (
        not isinstance(scores, list)
        or len(scores) != len(results)
        or any(type(score) is not int or not 0 <= score <=3 for score in scores)
    ):
        raise ValueError('Expected one integer score from 0 to 3 per results.')

    for score, res in zip(scores, results.values()):
        res['eval_score'] = f'{score}/3'

    return results
