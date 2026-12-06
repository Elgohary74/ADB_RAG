from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from pathlib import Path


@dataclass
class Chunk:
    chunk_id: str
    source_path: str
    text: str
    heading: str
    chunk_index: int


def _words(text: str) -> list[str]:
    return text.split()


def chunk_markdown_file(path: Path, repo_relative_source: str,
                        chunk_size: int = 100, overlap: int = 20) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")

    text = path.read_text(encoding="utf-8")
    sections: list[tuple[str, str]] = []
    heading = ""
    body: list[str] = []
    for line in text.splitlines():
        match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if match:
            if body:
                sections.append((heading, "\n".join(body).strip()))
            heading = match.group(2).strip()
            body = [line]
        else:
            body.append(line)
    if body:
        sections.append((heading, "\n".join(body).strip()))

    chunks: list[Chunk] = []
    for section_heading, section_text in sections:
        words = _words(section_text)
        if not words:
            continue
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_words = words[start:end]
            if not chunk_words:
                break
            chunk_text = " ".join(chunk_words)
            index = len(chunks)
            stable = f"{repo_relative_source}:{index}:{chunk_text[:80]}"
            digest = hashlib.sha1(stable.encode("utf-8")).hexdigest()[:12]
            chunks.append(Chunk(
                chunk_id=f"chunk-{digest}",
                source_path=repo_relative_source,
                text=chunk_text,
                heading=section_heading,
                chunk_index=index,
            ))
            if end == len(words):
                break
            start = end - overlap
    return chunks


def chunk_collection(root: Path, markdown_files: list[tuple[Path, str]],
                     chunk_size: int = 100, overlap: int = 20) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path, repo_source in markdown_files:
        chunks.extend(chunk_markdown_file(path, repo_source, chunk_size, overlap))
    if not chunks:
        raise ValueError("No non-empty chunks were found")
    return chunks
