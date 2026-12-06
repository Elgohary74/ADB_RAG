import json
from pathlib import Path

from main import build_engine


ROOT = Path(__file__).resolve().parent


def evaluate() -> list[dict]:
    questions = json.loads((ROOT / "rag_questions.json").read_text(encoding="utf-8"))
    engine = build_engine(chunk_size=100, overlap=20, threshold=0.22, M=16)
    results = []
    for item in questions:
        retrieved = engine.retrieve(item["question"], k=5, method="exact", ef=50)
        prompt = engine.build_prompt(item["question"], retrieved)
        answer, refs = engine.answer(item["question"], retrieved)
        results.append({
            **item,
            "retrieved": [
                {
                    "chunk_id": r.chunk.chunk_id,
                    "source_path": r.chunk.source_path,
                    "score": round(r.score, 6),
                    "text": r.chunk.text,
                }
                for r in retrieved
            ],
            "prompt_chars": len(prompt),
            "answer": answer,
            "citations": refs,
        })

    comparison_question = questions[0]["question"]
    comparison = {}
    for chunk_size, overlap in ((100, 20), (200, 40)):
        comparison_engine = build_engine(chunk_size, overlap, threshold=0.10, M=16)
        comparison[ f"{chunk_size}/{overlap}"] = {}
        for k in (2, 5):
            items = comparison_engine.retrieve(comparison_question, k=k,
                                               method="exact", ef=50)
            comparison[f"{chunk_size}/{overlap}"][f"k={k}"] = [
                {
                    "chunk_id": r.chunk.chunk_id,
                    "source_path": r.chunk.source_path,
                    "score": round(r.score, 6),
                }
                for r in items
            ]
    return {"cases": results, "comparison": comparison}


if __name__ == "__main__":
    output = evaluate()
    serialized = json.dumps(output, indent=2, ensure_ascii=True)
    (ROOT / "rag_evaluation.json").write_text(serialized, encoding="utf-8")
    print(serialized)
