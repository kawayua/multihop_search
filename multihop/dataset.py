from __future__ import annotations

import json
import random
from pathlib import Path

from .graph import KnowledgeGraph


def _paths(graph: KnowledgeGraph, start: str, pattern: tuple[str, ...], max_hops: int):
    frontier = [(start, [])]
    for relation in pattern[:max_hops]:
        next_frontier = []
        for entity, path in frontier:
            visited = {start, *(edge[2] for edge in path)}
            for rel, neighbor in graph.neighbors(entity, relation):
                if rel == relation and neighbor not in visited:
                    next_frontier.append((neighbor, path + [[entity, rel, neighbor]]))
        frontier = next_frontier
    return frontier


def generate_questions(graph: KnowledgeGraph, output: str | Path, per_depth: int = 7) -> list[dict]:
    patterns = {
        2: (("LIKES", "HAS_GENRE"), "Genre", "用户 {start} 喜欢的电影涉及哪些类型？"),
        3: (("LIKES", "HAS_GENRE", "HAS_GENRE_REV"), "Movie", "用户 {start} 喜欢的电影有哪些同类型电影？"),
        4: (("LIKES", "HAS_GENRE", "HAS_GENRE_REV", "RELEASED_IN"), "Year", "用户 {start} 喜欢的电影所关联的同类型电影分别是哪年上映的？"),
    }
    questions = []
    for depth, (pattern, target_type, template) in patterns.items():
        for start in sorted(e for e, kind in graph.entity_types.items() if kind == "User"):
            candidates = [(answer, path) for answer, path in _paths(graph, start, pattern, depth)
                          if graph.entity_types.get(answer) == target_type]
            if not candidates:
                continue
            candidates.sort(key=lambda pair: (pair[0], tuple(tuple(edge) for edge in pair[1])))
            answers = sorted({answer for answer, _ in candidates})
            questions.append({
                "id": f"q{len(questions) + 1:02d}", "question": template.format(start=start),
                "start": start, "relation_pattern": list(pattern), "target_type": target_type,
                "max_hops": depth, "expected_hops": depth, "answers": answers,
                "gold_path": candidates[0][1], "label": 1,
                "category": "multi_branch" if len(answers) > 1 else "positive",
            })
            if sum(q["expected_hops"] == depth for q in questions) >= per_depth:
                break
    counts = {depth: sum(q["expected_hops"] == depth for q in questions) for depth in (2, 3, 4)}
    if any(count < per_depth for count in counts.values()):
        raise RuntimeError(f"题集未达到每种跳数 {per_depth} 题：{counts}")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(questions, ensure_ascii=False, indent=2), encoding="utf-8")
    return questions


def _bounded_candidates(graph: KnowledgeGraph, user: str, limit: int, rng: random.Random) -> dict[int, list[tuple[list[str], list[list[str]]]]]:
    candidates: dict[int, list[tuple[list[str], list[list[str]]]]] = {2: [], 3: [], 4: []}
    for rel1, movie in graph.neighbors(user, "LIKES"):
        if rel1 != "LIKES":
            continue
        for rel2, genre in graph.neighbors(movie, "HAS_GENRE"):
            if rel2 != "HAS_GENRE":
                continue
            path2 = [[user, rel1, movie], [movie, rel2, genre]]
            candidates[2].append((["LIKES", "HAS_GENRE"], path2))
            for rel3, peer in graph.neighbors(genre, "HAS_GENRE_REV")[:8]:
                if rel3 != "HAS_GENRE_REV" or peer == movie:
                    continue
                path3 = path2 + [[genre, rel3, peer]]
                candidates[3].append((["LIKES", "HAS_GENRE", "HAS_GENRE_REV"], path3))
                for rel4, year in graph.neighbors(peer, "RELEASED_IN")[:2]:
                    if rel4 == "RELEASED_IN":
                        candidates[4].append((
                            ["LIKES", "HAS_GENRE", "HAS_GENRE_REV", "RELEASED_IN"],
                            path3 + [[peer, rel4, year]],
                        ))
            if all(len(candidates[depth]) >= limit for depth in (2, 3, 4)):
                break
        if all(len(candidates[depth]) >= limit for depth in (2, 3, 4)):
            break
    for paths in candidates.values():
        rng.shuffle(paths)
    return candidates


def _all_answers(graph: KnowledgeGraph, start: str, pattern: list[str], target_type: str) -> list[str]:
    states = [(start, frozenset({start}))]
    for relation in pattern:
        next_states = []
        for entity, visited in states:
            for rel, neighbor in graph.neighbors(entity, relation):
                if rel == relation and neighbor not in visited:
                    next_states.append((neighbor, visited | {neighbor}))
        states = next_states
        if not states:
            break
    return sorted({entity for entity, _ in states if graph.entity_types.get(entity) == target_type})


def make_full_splits(graph: KnowledgeGraph, questions: list[dict] | None, output_dir: str | Path,
                     seed: int = 41, per_start: int = 1) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    users = sorted(entity for entity, kind in graph.entity_types.items() if kind == "User")
    rng.shuffle(users)
    train_end = round(len(users) * 0.6)
    valid_end = round(len(users) * 0.8)
    assignment = {user: ("train" if index < train_end else "valid" if index < valid_end else "test")
                  for index, user in enumerate(users)}
    split = {name: [] for name in ("train", "valid", "test")}
    impossible = {2: "Year", 3: "Year", 4: "Genre"}
    question_number = 0

    for user in users:
        candidates = _bounded_candidates(graph, user, per_start, rng)
        for depth in (2, 3, 4):
            paths = candidates[depth]
            if not paths:
                continue
            pattern = paths[0][0]
            target_type = {2: "Genre", 3: "Movie", 4: "Year"}[depth]
            answers = _all_answers(graph, user, pattern, target_type)
            if not answers:
                continue
            positive = {
                "start": user, "relation_pattern": pattern, "target_type": target_type,
                "max_hops": depth, "expected_hops": depth, "answers": answers,
                "gold_path": paths[0][1], "label": 1,
                "category": "multi_branch" if len(answers) > 1 else "positive",
            }
            question_number += 1
            positive["id"] = f"q{question_number:05d}"
            positive["question"] = _question_text(positive)
            split[assignment[user]].append(positive)

            negative = dict(positive)
            negative.update({
                "id": f"q{question_number:05d}_type_neg", "target_type": impossible[depth],
                "answers": [], "gold_path": [], "label": 0,
                "category": "unanswerable_type_constraint",
            })
            negative["question"] = _question_text(negative)
            split[assignment[user]].append(negative)

            if depth == 4:
                dead_end = dict(positive)
                dead_end.update({
                    "id": f"q{question_number:05d}_dead_end",
                    "relation_pattern": pattern[:-1] + ["DEAD_END"],
                    "answers": [], "gold_path": [], "label": 0, "category": "dead_end",
                })
                dead_end["question"] = _question_text(dead_end)
                split[assignment[user]].append(dead_end)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in split.items():
        (output_dir / f"questions_{name}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    audit = {"generation_version": "formal-v3", "seed": seed, "split_unit": "start_user"}
    for name, rows in split.items():
        audit[name] = {
            "questions": len(rows), "unique_starts": len({row["start"] for row in rows}),
            "hops": {str(depth): sum(row["expected_hops"] == depth for row in rows) for depth in (2, 3, 4)},
            "categories": {category: sum(row["category"] == category for row in rows)
                           for category in sorted({row["category"] for row in rows})},
            "relation_patterns": sorted({" -> ".join(row["relation_pattern"]) for row in rows}),
        }
    start_sets = {name: {row["start"] for row in rows} for name, rows in split.items()}
    audit["leakage"] = {
        "train_valid_start_overlap": len(start_sets["train"] & start_sets["valid"]),
        "train_test_start_overlap": len(start_sets["train"] & start_sets["test"]),
        "valid_test_start_overlap": len(start_sets["valid"] & start_sets["test"]),
    }
    (output_dir / "split_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return split


def _question_text(question: dict) -> str:
    relation_text = " -> ".join(question["relation_pattern"])
    if question.get("label", 1) == 0:
        return f"在起点 {question['start']} 和关系模式 {relation_text} 下，是否能到达类型为 {question['target_type']} 的实体？"
    return f"从 {question['start']} 出发沿关系模式 {relation_text}，查询 {question['target_type']} 实体。"


def validate_gold_paths(graph: KnowledgeGraph, questions: list[dict]) -> None:
    for question in questions:
        if not question.get("label", 1):
            continue
        path = question["gold_path"]
        if len(path) != question["expected_hops"] or path[0][0] != question["start"]:
            raise ValueError(f"invalid gold path: {question['id']}")
        if path[-1][2] not in question["answers"]:
            raise ValueError(f"gold answer mismatch: {question['id']}")
        for index, edge in enumerate(path):
            if edge[1] != question["relation_pattern"][index] or (edge[1], edge[2]) not in graph.neighbors(edge[0]):
                raise ValueError(f"gold edge missing from graph: {question['id']}")
