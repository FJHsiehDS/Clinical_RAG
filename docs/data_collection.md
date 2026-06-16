# Data collection

## Knowledge base corpus

The RAG knowledge base is built from **25 common diseases** scraped from Mayo Clinic
"symptoms & causes" pages, spanning 7 categories: cardiovascular, neurological, gastrointestinal,
respiratory, endocrine/metabolic, musculoskeletal, and kidney/renal.

The scraper is [`src/clinical_rag/scrape.py`](../src/clinical_rag/scrape.py). For each page it:

1. fetches the HTML (with a polite 2-second delay between requests),
2. walks the `h2` section headings (falling back to `h3`), collecting paragraph and list text,
3. drops navigation/footer/marketing boilerplate by keyword, and deduplicates,
4. writes `data/disease_data/<Disease>.json`.

Each file is a list of sections -- exactly the shape `rag.load_all_json` consumes:

```json
[
  {"section": "Overview", "content": ["...", "..."]},
  {"section": "Symptoms", "content": ["..."]}
]
```

Re-scrape with:

```bash
python -m clinical_rag.scrape
```

This overwrites `data/disease_data/`. After re-scraping, rebuild the FAISS index by deleting
`vectorstore/faiss_index/` and running any entry point that calls `load_rag_system` (it rebuilds
the store when none is present).

## Evaluation dataset

The evaluation set is derived from **MedQuAD** (a public medical QA dataset). MedQuAD itself
(`medquad.csv`, ~22 MB) is **not committed** -- download it (e.g. the Kaggle "MedQuAD" dataset or
the original NLM release) and place it at `data/medquad.csv`.

[`scripts/prepare_evaluation_dataset.py`](../scripts/prepare_evaluation_dataset.py) maps MedQuAD
`focus_area` values onto the 7 categories, samples 200 in-scope questions plus 20 deliberately
out-of-scope ones (e.g. glaucoma, drug abuse), labels each with `is_relevant`, shuffles with a
fixed seed (42), and writes `data/evaluation_dataset.csv` (committed, ~220 rows). Regenerate with:

```bash
python scripts/prepare_evaluation_dataset.py
```

The committed `evaluation_dataset.csv` makes evaluation reproducible without needing `medquad.csv`;
the raw file is only required to regenerate the sample.
