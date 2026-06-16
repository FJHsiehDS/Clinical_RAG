"""Clinical RAG: a retrieval-augmented QA system over Mayo Clinic disease pages.

This module centralises the project's paths and model names so that every script
resolves files relative to the repository root, regardless of the working directory.
"""

from pathlib import Path

# Repository root, derived from this file's location (src/clinical_rag/__init__.py).
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Data and artifact locations.
DATA_DIR = PROJECT_ROOT / "data" / "disease_data"
EVAL_DATASET = PROJECT_ROOT / "data" / "evaluation_dataset.csv"
MEDQUAD_CSV = PROJECT_ROOT / "data" / "medquad.csv"
VECTOR_STORE_PATH = PROJECT_ROOT / "vectorstore" / "faiss_index"
RESULTS_DIR = PROJECT_ROOT / "results"

# Models. The FAISS index was built with this embedding model; changing it
# requires rebuilding the vector store (see scrape.py / rag.build_vectorstore).
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"

# Disease categories covered by the knowledge base, used in abstention messages.
DISEASE_CATEGORIES = [
    "Cardiovascular (e.g., heart disease, hypertension, stroke)",
    "Neurological (e.g., Alzheimer's, Parkinson's, epilepsy)",
    "Gastrointestinal (e.g., Crohn's disease, GERD, cirrhosis)",
    "Respiratory (e.g., asthma, COPD, pneumonia)",
    "Endocrine/Metabolic (e.g., diabetes, thyroid disorders)",
    "Musculoskeletal (e.g., arthritis, osteoporosis, fibromyalgia)",
    "Kidney/Renal (e.g., kidney disease, UTI, kidney stones)",
]

__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "EVAL_DATASET",
    "MEDQUAD_CSV",
    "VECTOR_STORE_PATH",
    "RESULTS_DIR",
    "EMBEDDING_MODEL_NAME",
    "LLM_MODEL_NAME",
    "DISEASE_CATEGORIES",
]
