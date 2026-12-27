from openai.types.chat import ChatCompletionMessageParam
from lib.query_enhancement import get_client

def gen_rag_answer(query: str, docs: list[str]) -> str:
    client = get_client()

    prompt = f"""
    You are a RAG agent for Webflyx, a movie streaming service.
    Your task is to provide a natural-language answer to the user's query based on documents retrieved during search.
    Provide a comprehensive answer that addresses the user's query.

    Query: {query}

    Documents:
    {'\n'.join(docs)}

    Answer:"""

    messages: list[ChatCompletionMessageParam] = [{'role': 'user', 'content': prompt}]
    response = client.chat.completions.create(model='openrouter/free', messages=messages)
    content = response.choices[0].message.content
    
    if not content:
        raise RuntimeError('LLM returned an empty response')
    return content.strip()
