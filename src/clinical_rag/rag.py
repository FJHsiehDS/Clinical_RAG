"""Core RAG pipeline: build/load the FAISS store and answer questions with confidence scoring.

The system retrieves disease information from a FAISS vector store, generates an answer
with a local LLM, and scores its own confidence. When confidence is low (e.g. the question
is outside the knowledge base), it abstains and returns a helpful fallback instead.
"""

import os
import json
from typing import Dict, List, Tuple

import numpy as np
import torch
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline

from clinical_rag import (
    DATA_DIR,
    DISEASE_CATEGORIES,
    EMBEDDING_MODEL_NAME,
    LLM_MODEL_NAME,
    VECTOR_STORE_PATH,
)

# Confidence thresholds: below these the system abstains rather than answer.
RETRIEVAL_CONFIDENCE_THRESHOLD = 0.5
ANSWER_CONFIDENCE_THRESHOLD = 0.6


# ================== Data loading & indexing ==================
def load_all_json(data_dir=DATA_DIR) -> List[str]:
    """Load every disease JSON file into flat "File / Section / Content" strings."""
    all_docs = []
    for filename in sorted(os.listdir(data_dir)):  # sorted -> reproducible chunk order
        if not filename.endswith(".json"):
            continue
        with open(os.path.join(data_dir, filename), "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            section = item.get("section", "Unknown Section")
            for content in item.get("content", []):
                all_docs.append(f"File: {filename}\nSection: {section}\nContent: {content}")
    print(f"Loaded {len(all_docs)} knowledge entries.")
    return all_docs


def split_texts(docs: List[str]):
    """Split documents into overlapping chunks suitable for embedding."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    return splitter.create_documents(docs)


def build_vectorstore(docs: List[str], embedding_model, persist_path=None) -> FAISS:
    """Embed documents and build a FAISS index, optionally persisting it to disk."""
    print("Computing text embeddings...")
    texts = split_texts(docs)
    vectorstore = FAISS.from_documents(texts, embedding_model)
    if persist_path:
        os.makedirs(os.path.dirname(persist_path), exist_ok=True)
        vectorstore.save_local(str(persist_path))
        print(f"Vector database saved to: {persist_path}")
    return vectorstore


def load_vectorstore(persist_path, embedding_model) -> FAISS:
    """Load a persisted FAISS index."""
    return FAISS.load_local(str(persist_path), embedding_model, allow_dangerous_deserialization=True)


def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> HuggingFaceEmbeddings:
    """Load the embedding model on GPU when available, otherwise CPU."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return HuggingFaceEmbeddings(model_name=model_name, model_kwargs={"device": device})


# ================== Answer generation ==================
def generate_answer(llm_pipe, context: str, query: str) -> str:
    """Generate a concise answer from the retrieved context using the local LLM."""
    prompt = (
        f"Based on the following information, answer the question:\n\n{context}\n\n"
        f"Question: {query}\n\nPlease provide a concise answer in English."
    )
    result = llm_pipe(prompt, max_new_tokens=512)
    if isinstance(result, list):
        return result[0]["generated_text"]
    return result


# ================== RAG with confidence scoring ==================
class RAGWithConfidence:
    """RAG that scores retrieval and answer confidence, and abstains when either is low."""

    def __init__(self, vectorstore, llm_pipe, embedding_model_name=EMBEDDING_MODEL_NAME,
                 retrieval_threshold=RETRIEVAL_CONFIDENCE_THRESHOLD,
                 answer_threshold=ANSWER_CONFIDENCE_THRESHOLD):
        self.vectorstore = vectorstore
        self.llm_pipe = llm_pipe
        self.retrieval_threshold = retrieval_threshold
        self.answer_threshold = answer_threshold
        self.embedding_model = SentenceTransformer(embedding_model_name)

    def _calculate_retrieval_confidence(self, docs_with_scores: List[Tuple]) -> float:
        """Convert FAISS L2 distances to similarities and average them into [0, 1]."""
        if not docs_with_scores:
            return 0.0
        # For L2 distance, similarity = 1 / (1 + distance).
        scores = [1 / (1 + score) for _, score in docs_with_scores]
        return float(np.mean(scores))

    def _calculate_answer_confidence(self, answer: str, context: str, query: str) -> float:
        """Blend answer-context groundedness and answer-query relevance into [0, 1]."""
        answer_emb = self.embedding_model.encode(answer, convert_to_tensor=True)
        context_emb = self.embedding_model.encode(context, convert_to_tensor=True)
        query_emb = self.embedding_model.encode(query, convert_to_tensor=True)

        groundedness = util.cos_sim(answer_emb, context_emb).item()
        relevance = util.cos_sim(answer_emb, query_emb).item()

        confidence = 0.6 * groundedness + 0.4 * relevance
        return max(0.0, min(1.0, confidence))

    def _generate_low_confidence_response(self) -> str:
        """Helpful fallback listing supported categories when the system abstains."""
        categories_str = "\n".join(f"- {cat}" for cat in DISEASE_CATEGORIES)
        return (
            "I was not able to retrieve an answer with high confidence. "
            "The question may be outside my current knowledge scope.\n\n"
            "I currently have information about the following disease categories:\n"
            f"{categories_str}\n\n"
            "Please rephrase your question or ask about topics within these categories."
        )

    def query(self, question: str, k: int = 3) -> Dict:
        """Answer a question, returning the answer plus confidence and abstention metadata."""
        docs_with_scores = self.vectorstore.similarity_search_with_score(question, k=k)
        retrieval_confidence = self._calculate_retrieval_confidence(docs_with_scores)

        docs = [doc for doc, _ in docs_with_scores]
        chunks = [d.page_content for d in docs]
        scores = [score for _, score in docs_with_scores]

        # Abstain early if retrieval itself is weak.
        if retrieval_confidence < self.retrieval_threshold:
            return {
                "answer": self._generate_low_confidence_response(),
                "confidence_score": retrieval_confidence,
                "retrieval_confidence": retrieval_confidence,
                "answer_confidence": 0.0,
                "should_answer": False,
                "retrieved_chunks": chunks,
                "retrieval_scores": scores,
            }

        context = "\n".join(chunks)
        answer = generate_answer(self.llm_pipe, context, question)
        answer_confidence = self._calculate_answer_confidence(answer, context, question)
        overall_confidence = 0.5 * retrieval_confidence + 0.5 * answer_confidence

        # Abstain if the generated answer is poorly grounded / irrelevant.
        if overall_confidence < self.answer_threshold:
            return {
                "answer": self._generate_low_confidence_response(),
                "confidence_score": overall_confidence,
                "retrieval_confidence": retrieval_confidence,
                "answer_confidence": answer_confidence,
                "should_answer": False,
                "retrieved_chunks": chunks,
                "retrieval_scores": scores,
            }

        return {
            "answer": answer,
            "confidence_score": overall_confidence,
            "retrieval_confidence": retrieval_confidence,
            "answer_confidence": answer_confidence,
            "should_answer": True,
            "retrieved_chunks": chunks,
            "retrieval_scores": scores,
        }


def load_rag_system() -> RAGWithConfidence:
    """Convenience builder: load the embedding model, FAISS store, LLM and wrap them."""
    print("Loading embedding model...")
    embedding_model = load_embedding_model()

    if os.path.exists(VECTOR_STORE_PATH):
        print("Loading existing vector store...")
        vectorstore = load_vectorstore(VECTOR_STORE_PATH, embedding_model)
    else:
        print("Vector store not found; building it from disease data...")
        vectorstore = build_vectorstore(load_all_json(), embedding_model, VECTOR_STORE_PATH)

    print("Loading local language model...")
    llm_pipe = pipeline("text-generation", model=LLM_MODEL_NAME, device_map="auto")
    return RAGWithConfidence(vectorstore, llm_pipe)


def main():
    """Run a few demo queries, including out-of-scope ones that trigger abstention."""
    rag_system = load_rag_system()

    test_queries = [
        "How to treat pneumonia",
        "What are the symptoms of diabetes",
        "How to prevent high blood pressure",
        "What is quantum computing?",   # out of scope
        "How to bake a chocolate cake?",  # out of scope
    ]

    print("\n" + "=" * 80)
    print("Running test queries with confidence scoring...")
    print("=" * 80)
    for query in test_queries:
        result = rag_system.query(query)
        print(f"\nQuestion: {query}")
        print(f"Confidence Score:       {result['confidence_score']:.3f}")
        print(f"  Retrieval Confidence: {result['retrieval_confidence']:.3f}")
        print(f"  Answer Confidence:    {result['answer_confidence']:.3f}")
        print(f"Should Answer:          {result['should_answer']}")
        print(f"\nAnswer:\n{result['answer']}\n")
        print("-" * 80)
    print("\nTesting complete.")


if __name__ == "__main__":
    main()
