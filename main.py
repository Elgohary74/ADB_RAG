import argparse
from pathlib import Path

from chunking import chunk_collection
from embeddings import TfidfModel
from rag import RagEngine


LABS_ROOT = Path(__file__).resolve().parent / "data"


def build_engine(chunk_size: int, overlap: int, threshold: float, M: int) -> RagEngine:
    files = []
    for lab in range(2, 9):
        lab_dir = LABS_ROOT / "labs" / f"lab{lab:02d}"
        for path in sorted(lab_dir.glob("*.md")):
            repo_source = f"labs/lab{lab:02d}/{path.name}"
            files.append((path, repo_source))
    chunks = chunk_collection(LABS_ROOT, files, chunk_size=chunk_size, overlap=overlap)
    model = TfidfModel().fit([c.text for c in chunks])
    vectors = model.transform([c.text for c in chunks])
    return RagEngine(chunks, model, vectors, threshold=threshold, M=M)


def main() -> None:
    parser = argparse.ArgumentParser(description="KnowledgeLens semantic document search")
    parser.add_argument("question", nargs="*", help="Natural-language question")
    parser.add_argument("--search", choices=["exact", "hnsw"], default="exact")
    parser.add_argument("-k", "--top-k", type=int, default=3)
    parser.add_argument("--ef", type=int, default=50)
    parser.add_argument("--M", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--overlap", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.22)
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--debug-prompt", action="store_true")
    args = parser.parse_args()
    question = " ".join(args.question).strip()
    if not question:
        parser.error("A question is required")

    engine = build_engine(args.chunk_size, args.overlap, args.threshold, args.M)
    retrieved = engine.retrieve(question, k=args.top_k, method=args.search, ef=args.ef)
    prompt = engine.build_prompt(question, retrieved)
    answer, references = engine.answer(question, retrieved)

    print(f"Search method: {args.search}")
    print("\nRetrieved passages:")
    if not retrieved:
        print("(none)")
    for i, item in enumerate(retrieved, start=1):
        print(f"[{i}] {item.chunk.chunk_id} | {item.chunk.source_path} "
              f"| cosine={item.score:.4f}")
        print(item.chunk.text)

    if args.debug_prompt or args.diagnostic:
        print("\nConstructed prompt:\n")
        print(prompt)

    print("\nAnswer:")
    print(answer)
    print("\nCitation references:")
    if references:
        for ref in references:
            print(f"- {ref['chunk_id']} | {ref['source_path']} | {ref['heading']}")
    else:
        print("(none)")

    if args.diagnostic:
        print("\nDiagnostic:")
        print(f"- retrieved={len(retrieved)}, usable="
              f"{sum(r.score >= args.threshold for r in retrieved)}, "
              f"threshold={args.threshold}")
        if args.search == "hnsw":
            print(f"- HNSW trace={engine.hnsw.trace}")


if __name__ == "__main__":
    main()
