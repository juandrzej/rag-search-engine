import argparse
import mimetypes
import base64
from openai.types.chat import ChatCompletionMessageParam

from lib.query_enhancement import get_client

def main() -> None:
    parser = argparse.ArgumentParser(description='Describe Image CLI')
    parser.add_argument('--query', required=True, type=str, help='text query to rewrite based on the image')
    parser.add_argument('--image', required=True, type=str, help='the path to an image file')
    args = parser.parse_args()

    mime, _ = mimetypes.guess_type(args.image)
    mime = mime or "image/jpeg"

    with open(args.image, 'rb') as f:
        img = f.read()

    client = get_client()
    system_prompt = """
    Given the included image and text query, rewrite the text query to improve search results from a movie database. Make sure to:
    - Synthesize visual and textual information
    - Focus on movie-specific details (actors, scenes, style, etc.)
    - Return only the rewritten query, without any additional commentary
    """

    data_url = f"data:{mime};base64,{base64.b64encode(img).decode()}"
    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": system_prompt.strip()},
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": args.query.strip()},
            ],
        }
    ]
    response = client.chat.completions.create(model='openrouter/free', messages=messages)

    content = response.choices[0].message.content
    if content is None:
        raise RuntimeError("No text in API response")

    print(f"Rewritten query: {content.strip()}")
    if response.usage is not None:
        print(f"Total tokens:    {response.usage.total_tokens}")

if __name__ == '__main__':
    main()
