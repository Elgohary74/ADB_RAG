# Lab 09 Report - KnowledgeLens


## Design

The application is organized into `chunking.py`, `embeddings.py`, `search.py`, `rag.py`,
`main.py`, `benchmark.py`, `evaluate_rag.py`, and tests. Markdown guides from Labs 02-08
are copied under `data/labs/`. Chunking preserves each latest Markdown heading and creates
overlapping word windows. Every chunk has a stable short SHA-1 identifier, source path,
heading and text.

TF-IDF is implemented with NumPy: token counts are document-frequency weighted, normalized
to unit vectors, and reused for questions. Exact search computes every cosine score and
sorts it. The simplified HNSW assigns random levels with seed 202300526, keeps neighbor
lists by layer, and uses greedy upper-layer navigation plus a bounded visited-set/priority
queue search at layer 0.

Retrieval constructs a numbered evidence prompt and the offline answerer selects the
strongest source sentences. Citations contain only retrieved chunk IDs. A top retrieved
score below 0.22, an empty query embedding, or no extracted sentence is insufficient
evidence. This threshold supplements, but does not replace, a citation-supported answer.

## Vector benchmark

The benchmark uses 1,000 seeded 32-dimensional normalized vectors and 10 normalized query
vectors, fixed M=16 and seed 202300526.

| setting | mean recall@10 | mean query time (ms) |
|---|---:|---:|
| ef=10, k=10, M=16 | 1.0000 | 62.8991 |
| ef=50, k=10, M=16 | 1.0000 | 67.8296 |

Both settings found every exact result in this run. Increasing ef slightly increased mean
query time while adding a larger exploration frontier. The result indicates that random
seeded 32-D TF-like geometric data had enough simple structure for both values to reach
all exact neighbors. It is a limitation of this small dense benchmark: recall does not
separate ef values. HNSW indexing is also implemented in Python and repeatedly computes
NumPy cosine operations, so exact timing is noisy and not a production comparison.

Actual HNSW trace for the first ef=50 benchmark query:

```text
entry_point: v0197
upper transitions: (4, v0478) -> (4, v0478) -> (3, v0478)
                  -> (2, v0285) -> (2, v0285) -> (1, v0285)
visited: 997
final candidates: v0395, v0934, v0304, v0897, v0542,
                  v0676, v0407, v0101, v0669, v0720
```

The trace shows a layer-4 entry, greedy transitions through layers 3, 2 and 1, then final
layer-0 exploration. The printed visited count is diagnostic only; final results are the
best k visited/distinct identifiers.

## RAG evaluation

The five questions were run with exact search, k=5, 100-word chunks and 20-word overlap.
Scores below are evidence snapshots; supported means the cited text actually answers or
correctly qualifies the claim.

| case | expected source(s) | top retrieved source(s) and scores | answer/citation | supported |
|---|---|---|---|---|
| Direct: LRU replacement policy | labs/lab02/README.md | lab02 0.2293, 0.1997 | Clock approximation sentence and citation | Yes |
| Paraphrased: safe crash log | labs/lab08/README.md | lab08 0.2669, 0.2213 | CLRs/checkpoints and disaster RPO/RTO citations | Yes |
| Two passages: row vs column storage | labs/lab02/README.md | lab02 0.3723, 0.1966 | Buffer-pool and row/column comparison citations | Partial |
| Unrelated Mars price | none | lab04/lab06/lab05 | Insufficient evidence | Yes/abstained |
| Misleading: NumPy always faster | labs/lab05/README.md | lab05 0.2217 and lab05 0.1974 | Correctly challenges universal-premise claim | Yes |

The direct answer should ideally quote the exact LRU definition; the extractive answer
produces a comparison sentence instead and can include surrounding-but-not-answering text.
The misleading case is treated specially: "always" triggers a contradiction/evidence check
against the source statement that NumPy can be slower.

## Chunk size and k comparison

The direct question `What replacement policy is used by LRU?` was compared with exact search.

| chunking | k=2 top source/score | k=5 top source/score |
|---|---|---|
| 100 words / 20 overlap | lab02, 0.229275; lab02, 0.199698 | lab02, 0.229275; lab02, 0.199698; lab08, 0.131572; lab08, 0.117731 |
| 200 words / 40 overlap | lab02, 0.251617; lab02, 0.148825 | lab02, 0.251617; lab02, 0.148825; lab08, 0.130640; lab08, 0.107221 |

For k=2, the 200-word configuration raised the top score but returned a 0.148825 second
passage rather than the 0.199698 result under 100-word chunks. k=5 added irrelevant Lab 08
passages only under the smaller 100-word configuration in this snapshot. Chunk boundaries
affect overlap and TF-IDF terms; k alone cannot prove that all retrieved context is useful.

## Limitations and failure

The extractive generator does not generate novel synthesis and is weaker than an instruction
LLM on multi-passage questions. The TF-IDF model is lexical: paraphrases with few shared
terms can retrieve weaker passages. The observed chunking/k comparison shows that more
retrieval does not necessarily improve answer support. Citations are valid only for the
retrieved chunk set, and thresholding is a retrievability guard rather than proof that an
answer is supported; final claims are checked by source-text evidence in the evaluation
record.

## Tests

`test_search.py` contains six executable unittest cases covering exact ranking, HNSW
distinct k-NN results, overlap and non-empty chunking, citation resolution, threshold
abstention and empty query validation.
