# Clinical RAG

A retrieval-augmented question-answering system for common diseases, built on Mayo Clinic
content. It retrieves disease information with a FAISS vector store, generates answers with a
local LLM, and **scores its own confidence so it can abstain on out-of-scope questions** instead
of hallucinating.

```
question --> [embed] --> FAISS retrieval --> confidence check --> abstain (low)
                                          \-> Qwen2-1.5B answer --> confidence check --> answer / abstain
```

## Why this design

Medical QA has an asymmetric cost profile: a confident wrong answer is far worse than "I don't
know." The system therefore treats *knowing when not to answer* as a first-class objective:

- **Retrieval confidence** -- FAISS L2 distances converted to similarities and averaged. If the
  best matches are weak, the system abstains before ever calling the LLM (cheap and safe).
- **Answer confidence** -- semantic similarity of the generated answer to (a) the retrieved
  context (groundedness) and (b) the question (relevance), blended `0.6 * groundedness + 0.4 * relevance`.
- **Abstention** -- if either confidence is below threshold, the system returns a helpful fallback
  listing the categories it *does* cover, rather than guessing.

## Stack

| Component | Choice | Notes |
|-----------|--------|-------|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | 384-dim, fast, strong for short clinical text |
| Vector store | FAISS | ~2.5k chunks (`chunk_size=300`, `overlap=50`) |
| LLM | `Qwen/Qwen2-1.5B-Instruct` | runs locally, no API key; see model selection below |
| Eval | Non-LLM metrics + optional RAGAS | objective by default, LLM-judge optional |

The LLM was chosen empirically against five other ~1-2B open models ([results/model_selection.csv](results/model_selection.csv)):

| Model | Answer Supported | Top-3 Keyword Acc | Avg Score |
|-------|------------------|-------------------|-----------|
| **Qwen2-1.5B-Instruct** | **0.48** | **0.73** | **0.75** |
| stablelm-2-zephyr-1.6b | 0.15 | 0.30 | 0.56 |
| TinyLlama-1.1B-Chat | 0.18 | 0.10 | 0.52 |
| phi-2 | 0.00 | 0.00 | 0.45 |

## Quickstart

```bash
pip install -e .                       # install the clinical_rag package + deps

# Ask questions interactively (downloads the LLM on first run)
python -m clinical_rag.rag             # runs a few demo queries

# Or use the API
python -c "from clinical_rag.rag import load_rag_system; \
           print(load_rag_system().query('What are the symptoms of asthma?')['answer'])"
```

See [notebooks/demo.ipynb](notebooks/demo.ipynb) for an annotated walkthrough.

## Evaluation

```bash
python -m clinical_rag.evaluate              # objective non-LLM metrics over 220 QA pairs
python -m clinical_rag.evaluate --limit 10   # quick smoke test
python -m clinical_rag.evaluate --ragas --api-key $GEMINI_API_KEY   # optional LLM-as-judge
```

Latest non-LLM results (220 questions: 200 in-scope from MedQuAD, 20 out-of-scope) --
full report at [results/evaluation_report.md](results/evaluation_report.md):

| Dimension | Metric | Score |
|-----------|--------|-------|
| Answer quality | BERTScore F1 | 0.80 |
| Answer quality | Semantic similarity | 0.51 |
| Retrieval | Avg Q-to-context similarity | 0.56 |
| Abstention | Precision | 0.95 |
| Abstention | Recall | 0.70 |
| Abstention | F1 | 0.80 |

The high abstention **precision (0.95)** is the headline: when the system answers, it is almost
always answering an in-scope question (only 8 hallucinations out of 20 out-of-scope questions).
Recall is lower (0.70) because the conservative thresholds also cause it to abstain on some
answerable questions -- the deliberate trade-off discussed in [docs/architecture.md](docs/architecture.md).

## Project layout

```
src/clinical_rag/    rag.py (pipeline + confidence), scrape.py (data), evaluate.py (metrics)
scripts/             prepare_evaluation_dataset.py, generate_evaluation_report.py
notebooks/demo.ipynb annotated walkthrough
data/                disease_data/ (25-disease corpus), evaluation_dataset.csv
vectorstore/         prebuilt FAISS index
results/             evaluation outputs + report
docs/                architecture.md, data_collection.md
```

## Caveats

This is a portfolio / capstone project, **not** medical advice or a production system.

- The evaluation's 200 "relevant" questions are sampled from MedQuAD and mapped to the 7 disease
  *categories* the corpus covers; some ask about diseases not in the 25-disease corpus, so answer
  metrics partly measure category-level generalization, not just recall of indexed facts.
- A couple of out-of-scope questions (e.g. breast/prostate cancer) overlap diseases that *are*
  indexed, so the abstention labels are mildly conservative.
- The corpus is a 25-disease snapshot of Mayo Clinic pages; see [docs/data_collection.md](docs/data_collection.md).
