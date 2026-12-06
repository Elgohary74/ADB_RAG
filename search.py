"""Exact and simplified HNSW cosine search."""

from __future__ import annotations

import heapq
import random
from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class SearchResult:
    identifier: str
    score: float


def cosine_similarity(query: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    if query.ndim != 1 or vectors.ndim != 2 or query.shape[0] != vectors.shape[1]:
        raise ValueError("Invalid vector dimensions")
    qnorm = np.linalg.norm(query)
    if qnorm == 0:
        return np.zeros(vectors.shape[0], dtype=np.float64)
    q = query / qnorm
    norms = np.linalg.norm(vectors, axis=1)
    scores = np.zeros(vectors.shape[0], dtype=np.float64)
    np.divide(vectors @ q, np.maximum(norms, np.finfo(float).eps), out=scores)
    return scores


def exact_search(query: np.ndarray, vectors: np.ndarray,
                 identifiers: Iterable[str], k: int) -> list[SearchResult]:
    ids = list(identifiers)
    if k <= 0:
        raise ValueError("k must be positive")
    scores = cosine_similarity(query, vectors)
    order = np.argsort(-scores, kind="stable")[:k]
    return [SearchResult(ids[int(i)], float(scores[int(i)])) for i in order]


class SimpleHNSW:
    def __init__(self, vectors: np.ndarray, identifiers: Iterable[str],
                 M: int = 16, seed: int = 42, ml: float = 1 / 2.302585093):
        if vectors.ndim != 2 or len(vectors) != len(list(identifiers)):
            raise ValueError("Vectors and identifiers must have matching dimensions")
        if M <= 0:
            raise ValueError("M must be positive")
        self.vectors = vectors
        self.ids = list(identifiers)
        self.M = M
        self.rng = random.Random(seed)
        self.ml = ml
        self.max_level = 0
        self.entry_point: int | None = None
        self.graph: list[dict[int, list[int]]] = []
        self.trace: dict = {}
        self._build()

    def _random_level(self) -> int:
        level = 0
        while self.rng.random() < 0.25:
            level += 1
        return level

    def _score(self, a: int, query: np.ndarray) -> float:
        score = cosine_similarity(query, self.vectors[[a]])[0]
        return float(score)

    def _build(self) -> None:
        for i in range(len(self.ids)):
            level = self._random_level()
            node = {layer: [] for layer in range(level + 1)}
            self.graph.append(node)
            if self.entry_point is None:
                self.entry_point = i
                self.max_level = level
                continue

            for layer in range(level, -1, -1):
                existing = [j for j in range(i) if layer in self.graph[j]]
                if not existing:
                    continue
                nearest = sorted(existing, key=lambda j: self._score(j, self.vectors[i]),
                                 reverse=True)[:self.M]
                for j in nearest:
                    self.graph[i][layer].append(j)
                    self.graph[j][layer].append(i)
                    if len(self.graph[j][layer]) > self.M:
                        keep = sorted(
                            self.graph[j][layer],
                            key=lambda n: float(cosine_similarity(
                                self.vectors[j], self.vectors[[n]])[0]),
                            reverse=True,
                        )[:self.M]
                        self.graph[j][layer] = keep
            if level > self.max_level:
                self.entry_point = i
                self.max_level = level

    def search(self, query: np.ndarray, k: int = 10, ef: int = 50) -> list[SearchResult]:
        if k <= 0 or ef <= 0:
            raise ValueError("k and ef must be positive")
        if self.entry_point is None:
            return []

        entry = self.entry_point
        upper_trace: list[tuple[int, int]] = []
        for layer in range(self.max_level, 0, -1):
            improved = True
            while improved:
                improved = False
                best = entry
                best_score = self._score(entry, query)
                for neighbor in self.graph[entry].get(layer, []):
                    score = self._score(neighbor, query)
                    if score > best_score:
                        best, best_score = neighbor, score
                if best != entry:
                    upper_trace.append((layer, best))
                    entry = best
                    improved = True
            upper_trace.append((layer, entry))

        candidates = [(-self._score(entry, query), entry)]
        heapq.heapify(candidates)
        visited = {entry}
        while candidates:
            _, current = heapq.heappop(candidates)
            for neighbor in self.graph[current].get(0, []):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                heapq.heappush(candidates, (-self._score(neighbor, query), neighbor))
                if len(candidates) > ef:
                    worst = heapq.nlargest(1, candidates)[0]
                    candidates.remove(worst)
                    heapq.heapify(candidates)

        unique = sorted(set(visited), key=lambda i: self._score(i, query), reverse=True)[:k]
        self.trace = {
            "entry_point": self.entry_point,
            "upper_transitions": upper_trace,
            "visited_count": len(visited),
            "final_candidate_ids": [self.ids[i] for i in unique],
        }
        return [SearchResult(self.ids[i], self._score(i, query)) for i in unique]
