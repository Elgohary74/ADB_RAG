
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

import numpy as np


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return [match.lower() for match in TOKEN_RE.findall(text)]


class TfidfModel:
    def __init__(self, max_features: int = 5000):
        self.max_features = max_features
        self.vocabulary: dict[str, int] = {}

    def fit(self, documents: Iterable[str]) -> "TfidfModel":
        docs = list(documents)
        counts: Counter[str] = Counter()
        df: Counter[str] = Counter()
        for doc in docs:
            tokens = tokenize(doc)
            counts.update(tokens)
            df.update(set(tokens))
        terms = [term for term, _ in counts.most_common(self.max_features)]
        self.vocabulary = {term: i for i, term in enumerate(terms)}
        self._idf = np.ones(len(self.vocabulary), dtype=np.float64)
        for term, index in self.vocabulary.items():
            self._idf[index] = math.log((1.0 + len(docs)) / (1.0 + df[term])) + 1.0
        return self

    def transform(self, texts: Iterable[str]) -> np.ndarray:
        docs = list(texts)
        matrix = np.zeros((len(docs), len(self.vocabulary)), dtype=np.float64)
        for row, doc in enumerate(docs):
            counts = Counter(tokenize(doc))
            total = sum(counts.values())
            if total == 0:
                continue
            for term, count in counts.items():
                index = self.vocabulary.get(term)
                if index is not None:
                    matrix[row, index] = (count / total) * self._idf[index]
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms != 0)
        return matrix
