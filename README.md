# KnowledgeLens - Lab 09 Practice

Student ID: **202300526**

KnowledgeLens is a standalone NumPy/Python semantic document search and offline RAG CLI.
It uses a custom TF-IDF embedding model, exact cosine k-NN search, a simplified HNSW index,
configurable Markdown chunking, extractive answers, citations, and abstention.

## Requirements

Python 3.10+ and NumPy.

```powershell
python -m pip install -r requirements.txt
```

No internet model or API key is required.

## Document acquisition

The included `data\labs\lab02` through `data\labs\lab08` folders are copies of the
corresponding guides in Labs 02-08 of the course repository. To refresh them from a
checkout, copy `labs/labXX/README.md` and any additional guide such as Lab 03's
`LAB03_NOTES.md` into the matching `data/labs/labXX` folder. Source paths remain in
repository-relative form (for example, `labs/lab02/README.md`).

## Run the application

From the repository root:

```powershell
python main.py "What does the write-ahead log do?" --search exact -k 3 --chunk-size 100 --overlap 20 --threshold 0.10
python main.py "Compare row and column storage" --search hnsw -k 5 --ef 50 --diagnostic
python main.py "What is the capital of Mars?" --debug-prompt
```

CLI options:

- `--search exact|hnsw`
- `-k`, `--top-k`
- `--ef`
- `--M`
- `--chunk-size`
- `--overlap`
- `--threshold`
- `--debug-prompt`
- `--diagnostic`

## Run experiments and tests

```powershell
python benchmark.py
python evaluate_rag.py
python -m unittest -v test_search.py
```
