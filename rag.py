"""RAG retrieval, prompt construction and offline extractive answering."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from chunking import Chunk
from embeddings import TfidfModel, tokenize
from search import SimpleHNSW, exact_search


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


class RagEngine:
    def __init__(self, chunks: list[Chunk], model: TfidfModel,
                 vectors: np.ndarray, threshold: float = 0.10,
                 M: int = 16, seed: int = 42):
        self.chunks = chunks
        self.model = model
        self.vectors = vectors
        self.threshold = threshold
        self.hnsw = SimpleHNSW(vectors, [c.chunk_id for c in chunks], M=M, seed=seed)

    def retrieve(self, question: str, k: int = 3, method: str = "exact",
                 ef: int = 50) -> list[RetrievedChunk]:
        if not question.strip():
            raise ValueError("Question must not be empty")
        q = self.model.transform([question])[0]
        if not np.any(q):
            return []
        if method == "exact":
            matches = exact_search(q, self.vectors,
                                   [c.chunk_id for c in self.chunks], k)
        elif method == "hnsw":
            matches = self.hnsw.search(q, k=k, ef=ef)
        else:
            raise ValueError("method must be 'exact' or 'hnsw'")
        by_id = {c.chunk_id: c for c in self.chunks}
        return [RetrievedChunk(by_id[m.identifier], m.score) for m in matches]

    def build_prompt(self, question: str, retrieved: list[RetrievedChunk]) -> str:
        lines = [
            "Answer only from the supplied evidence. Cite factual statements using "
            "[chunk-id] references. If the evidence does not support an answer, say "
            "'Insufficient evidence.' Do not invent source identifiers.",
            "",
            f"Question: {question}",
            "",
            "Evidence:",
        ]
        for i, item in enumerate(retrieved, start=1):
            lines.append(
                f"[{i}] {item.chunk.chunk_id} | {item.chunk.source_path}\n"
                f"{item.chunk.text}"
            )
        return "\n".join(lines)

    def answer(self, question: str, retrieved: list[RetrievedChunk]) -> tuple[str, list[dict]]:
        usable = [item for item in retrieved if item.score >= self.threshold]
        if not usable:
            return "Insufficient evidence.", []

        if re.search(r"\balways\b", question, re.IGNORECASE):
            contrast = re.compile(
                r"(?i)(.{0,80}\b(?:not always|can be slower|may be slower|does not guarantee|limitation)\b.{0,180})"
            )
            for item in retrieved:
                match = contrast.search(item.chunk.text)
                if match:
                    sentence = match.group(1).strip()
                    if not sentence.endswith((".", "!", "?")):
                        sentence += "."
                    return (
                        f"The premise is not supported; {sentence} "
                        f"[{item.chunk.chunk_id}]",
                        [{
                            "chunk_id": item.chunk.chunk_id,
                            "source_path": item.chunk.source_path,
                            "heading": item.chunk.heading,
                        }],
                    )

        question_tokens = set(tokenize(question))
        scored_sentences: list[tuple[float, str, Chunk]] = []
        seen: set[str] = set()
        for item in usable:
            sentences = re.split(r"(?<=[.!?])\s+", item.chunk.text)
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) < 20:
                    continue
                key = sentence.lower()
                if key in seen:
                    continue
                seen.add(key)
                overlap = len(question_tokens.intersection(tokenize(sentence)))
                total = len(tokenize(sentence))
                score = overlap / max(1, total) + item.score
                scored_sentences.append((score, sentence, item.chunk))

        if not scored_sentences:
            return "Insufficient evidence.", []

        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        top = scored_sentences[:2]
        answer_parts = []
        references: list[dict] = []
        for _, sentence, chunk in top:
            answer_parts.append(f"{sentence} [{chunk.chunk_id}]")
            references.append({
                "chunk_id": chunk.chunk_id,
                "source_path": chunk.source_path,
                "heading": chunk.heading,
            })
        return " ".join(answer_parts), references
