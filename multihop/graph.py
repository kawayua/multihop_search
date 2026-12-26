from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class KnowledgeGraph:
    triples: list[tuple[str, str, str]] = field(default_factory=list)
    triple_set: set[tuple[str, str, str]] = field(default_factory=set)
    entity_types: dict[str, str] = field(default_factory=dict)
    movie_info: dict[str, dict[str, str]] = field(default_factory=dict)
    adjacency: dict[str, list[tuple[str, str]]] = field(default_factory=lambda: defaultdict(list))

    def add_triple(self, head: str, relation: str, tail: str, add_inverse: bool = False) -> None:
        self.triples.append((head, relation, tail))
        self.triple_set.add((head, relation, tail))
        self.adjacency[head].append((relation, tail))
        if add_inverse:
            inverse = f"{relation}_REV"
            self.triples.append((tail, inverse, head))
            self.triple_set.add((tail, inverse, head))
            self.adjacency[tail].append((inverse, head))

    def neighbors(self, entity: str, relation: str | None = None) -> list[tuple[str, str]]:
        edges = self.adjacency.get(entity, [])
        return [(rel, dst) for rel, dst in edges if relation is None or rel == relation]

    def label(self, entity: str) -> str:
        if entity.startswith("Movie:"):
            return self.movie_info.get(entity.removeprefix("Movie:"), {}).get("title", entity)
        return entity

    def stats(self) -> dict[str, int]:
        return {"triples": len(self.triples), "entities": len(self.entity_types)}


def _movie_year(title: str) -> str | None:
    match = re.search(r"\((\d{4})\)\s*$", title)
    return match.group(1) if match else None


def build_graph(data_dir: str | Path, min_user_ratings: int = 5, min_movie_ratings: int = 5,
                like_threshold: float = 4.0) -> KnowledgeGraph:
    data_dir = Path(data_dir)
    with (data_dir / "movies.csv").open(encoding="utf-8", newline="") as fh:
        movies = list(csv.DictReader(fh))
    with (data_dir / "ratings.csv").open(encoding="utf-8", newline="") as fh:
        ratings = list(csv.DictReader(fh))

    movie_counts: defaultdict[str, int] = defaultdict(int)
    user_counts: defaultdict[str, int] = defaultdict(int)
    for row in ratings:
        movie_counts[row["movieId"]] += 1
        user_counts[row["userId"]] += 1
    valid_movies = {mid for mid, count in movie_counts.items() if count >= min_movie_ratings}
    valid_users = {uid for uid, count in user_counts.items() if count >= min_user_ratings}

    graph = KnowledgeGraph()
    for row in movies:
        mid = row["movieId"]
        if mid not in valid_movies:
            continue
        movie = f"Movie:{mid}"
        graph.entity_types[movie] = "Movie"
        graph.movie_info[mid] = {"title": row["title"], "genres": row["genres"]}
        year = _movie_year(row["title"])
        if year:
            year_entity = f"Year:{year}"
            graph.entity_types[year_entity] = "Year"
            graph.add_triple(movie, "RELEASED_IN", year_entity, add_inverse=True)
        for genre in row["genres"].split("|"):
            if genre and genre != "(no genres listed)":
                genre_entity = f"Genre:{genre}"
                graph.entity_types[genre_entity] = "Genre"
                graph.add_triple(movie, "HAS_GENRE", genre_entity, add_inverse=True)

    for row in ratings:
        if row["userId"] not in valid_users or row["movieId"] not in valid_movies:
            continue
        if float(row["rating"]) >= like_threshold:
            user = f"User:{row['userId']}"
            movie = f"Movie:{row['movieId']}"
            graph.entity_types[user] = "User"
            graph.add_triple(user, "LIKES", movie, add_inverse=True)

    return graph
