def keyword_search(movies: list[dict], query: str, limit: int = 5) -> list[dict]:
    matches: list[dict] = []
    for movie in movies:
        if query in movie['title']:
            matches.append(movie)
            if len(matches) >= limit:
                break
    return matches
