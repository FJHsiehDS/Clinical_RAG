# Architecture

How the pipeline fits together and why the confidence/abstention design is shaped the way it is.

## Pipeline

```
                       data/disease_data/*.json
                                 |
                load_all_json -> split (300/50) -> embed (MiniLM)
                                 |
                         vectorstore/faiss_index   (built once, persisted)
                                 |
  question --> similarity_search_with_score(k=3) --> retrieval confidence
                                 |                          |
                                 |                   < threshold? --> ABSTAIN
                                 v
                    Qwen2-1.5B answer from context
                                 |
                        answer confidence (groundedness + relevance)
                                 |
                       overall < threshold? --> ABSTAIN  else  ANSWER
```

All of this lives in [`src/clinical_rag/rag.py`](../src/clinical_rag/rag.py); paths and model
names are centralized in [`src/clinical_rag/__init__.py`](../src/clinical_rag/__init__.py) so the
code is location-independent.

## Indexing

- **Loading** (`load_all_json`) flattens each disease JSON into `File / Section / Content` strings.
  Files are read in sorted order so a rebuild produces a deterministic chunk ordering.
- **Chunking** uses `RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)` -- small
  chunks keep retrieval focused on a single fact, which matters for short symptom/treatment text.
- **Embedding** uses `all-MiniLM-L6-v2` (384-dim). It is fast, runs on CPU, and is well suited to
  the short, factual sentences in the corpus.
- The FAISS index is **built once and persisted** to `vectorstore/faiss_index/`. The committed
  index was built with the embedding model above; changing the model requires rebuilding it
  (delete the directory and re-run, or call `rag.build_vectorstore`).

## Confidence scoring

The `RAGWithConfidence` class computes two independent signals.

**Retrieval confidence** -- FAISS returns L2 distances; each is converted with
`similarity = 1 / (1 + distance)` and averaged over the top-`k`. This is checked *before* the LLM
runs, so clearly out-of-scope questions are rejected cheaply.

**Answer confidence** -- after generation, the answer is embedded and compared to:
- the retrieved context (groundedness -- is the answer supported by what we retrieved?), and
- the question (relevance -- does the answer actually address what was asked?).

These combine as `0.6 * groundedness + 0.4 * relevance`, clipped to `[0, 1]`. Groundedness is
weighted higher because an ungrounded answer is the failure mode we most want to catch.

The overall score blends the two equally: `0.5 * retrieval + 0.5 * answer`.

## Abstention thresholds and the precision/recall trade-off

Two thresholds gate answering (defaults in `rag.py`):

- `RETRIEVAL_CONFIDENCE_THRESHOLD = 0.5`
- `ANSWER_CONFIDENCE_THRESHOLD = 0.6`

In medical QA, a confident-but-wrong answer is more harmful than an abstention, so the thresholds
are tuned for **high abstention precision at the cost of recall**. The evaluation bears this out:
precision 0.95 vs recall 0.70 -- the system rarely answers an out-of-scope question (8 of 20), but
it also declines some answerable ones. The fallback message lists the supported disease categories
so users can rephrase.

To make the system more permissive (higher recall, more risk), lower the thresholds; to make it
more cautious, raise them. They are constructor arguments on `RAGWithConfidence`, so this can be
swept without touching the pipeline.

## Evaluation design

Two complementary tracks, both in [`src/clinical_rag/evaluate.py`](../src/clinical_rag/evaluate.py):

- **Non-LLM (default)** -- objective and reproducible, no API key. Retrieval quality (semantic
  similarity, BM25, diversity), answer quality (ROUGE, BERTScore, semantic similarity), and the
  abstention decision scored as a binary classification (`is_relevant` vs `should_answer`)
  yielding precision/recall/F1.
- **RAGAS (optional)** -- LLM-as-judge metrics (faithfulness, answer relevancy, context
  precision/recall) via Gemini. Kept behind `--ragas` because it needs a key and is
  non-deterministic; the non-LLM track is the reproducible default.

The abstention metrics are the most informative part: they directly measure the design goal
(knowing when not to answer), independent of corpus size.
