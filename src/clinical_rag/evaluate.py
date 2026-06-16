"""Evaluate the Clinical RAG system.

Two complementary modes:

* **Non-LLM (default)** -- objective, reproducible metrics that need no API key:
  retrieval quality (semantic similarity, BM25, diversity), answer quality
  (ROUGE, BERTScore, semantic similarity) and confidence-based abstention
  (precision / recall / F1 of the "should I answer?" decision).
* **RAGAS (``--ragas``)** -- LLM-as-judge metrics (faithfulness, answer relevancy,
  context precision/recall) using Google Gemini. Requires a Gemini API key and the
  optional ``ragas`` extra (``pip install -e ".[ragas]"``).

Usage::

    python -m clinical_rag.evaluate                 # non-LLM eval over the full dataset
    python -m clinical_rag.evaluate --limit 10      # quick smoke test on 10 samples
    python -m clinical_rag.evaluate --ragas --api-key $GEMINI_API_KEY
"""

import argparse
import json
import os
import warnings
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support
from sentence_transformers import SentenceTransformer, util
from tqdm import tqdm

from clinical_rag import EMBEDDING_MODEL_NAME, EVAL_DATASET, RESULTS_DIR
from clinical_rag.rag import RAGWithConfidence, load_rag_system

# Suppress the harmless RoBERTa pooler warning emitted by BERTScore.
warnings.filterwarnings("ignore", message="Some weights of RobertaModel")

# Optional metric libraries -- degrade gracefully if not installed.
try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    print("Warning: rouge-score not installed. ROUGE metrics will be skipped.")
    ROUGE_AVAILABLE = False

try:
    from bert_score import score as bert_score_fn
    BERT_SCORE_AVAILABLE = True
except ImportError:
    print("Warning: bert-score not installed. BERT Score will be skipped.")
    BERT_SCORE_AVAILABLE = False

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    print("Warning: rank-bm25 not installed. BM25 metrics will be skipped.")
    BM25_AVAILABLE = False


class NonLLMEvaluator:
    """Objective, reproducible RAG metrics that do not require an LLM judge."""

    def __init__(self, embedding_model_name: str = EMBEDDING_MODEL_NAME):
        self.embedding_model = SentenceTransformer(embedding_model_name)
        if ROUGE_AVAILABLE:
            self.rouge_scorer = rouge_scorer.RougeScorer(
                ["rouge1", "rouge2", "rougeL"], use_stemmer=True
            )

    def calculate_retrieval_metrics(self, question: str, ground_truth: str,
                                    retrieved_chunks: List[str]) -> Dict[str, float]:
        """Semantic similarity, retrieval diversity and BM25 over the retrieved chunks."""
        metrics = {}
        question_emb = self.embedding_model.encode(question, convert_to_tensor=True)
        ground_truth_emb = self.embedding_model.encode(ground_truth, convert_to_tensor=True)
        chunk_embs = self.embedding_model.encode(retrieved_chunks, convert_to_tensor=True)

        q_to_ctx_sims = [util.cos_sim(question_emb, c).item() for c in chunk_embs]
        metrics["avg_q_to_ctx_similarity"] = np.mean(q_to_ctx_sims)
        metrics["max_q_to_ctx_similarity"] = np.max(q_to_ctx_sims)

        gt_to_ctx_sims = [util.cos_sim(ground_truth_emb, c).item() for c in chunk_embs]
        metrics["avg_gt_to_ctx_similarity"] = np.mean(gt_to_ctx_sims)
        metrics["max_gt_to_ctx_similarity"] = np.max(gt_to_ctx_sims)

        # Diversity = 1 - mean pairwise similarity (higher means less redundant chunks).
        if len(chunk_embs) > 1:
            pairwise_sims = [
                util.cos_sim(chunk_embs[i], chunk_embs[j]).item()
                for i in range(len(chunk_embs))
                for j in range(i + 1, len(chunk_embs))
            ]
            metrics["retrieval_diversity"] = 1 - np.mean(pairwise_sims)
        else:
            metrics["retrieval_diversity"] = 0.0

        if BM25_AVAILABLE:
            tokenized_chunks = [chunk.lower().split() for chunk in retrieved_chunks]
            bm25 = BM25Okapi(tokenized_chunks)
            bm25_scores = bm25.get_scores(question.lower().split())
            metrics["avg_bm25_score"] = np.mean(bm25_scores)
            metrics["max_bm25_score"] = np.max(bm25_scores)

        return metrics

    def calculate_answer_metrics(self, generated_answer: str, ground_truth: str,
                                 question: str) -> Dict[str, float]:
        """Semantic similarity, ROUGE and BERTScore between the answer and ground truth."""
        metrics = {}
        gen_emb = self.embedding_model.encode(generated_answer, convert_to_tensor=True)
        gt_emb = self.embedding_model.encode(ground_truth, convert_to_tensor=True)
        q_emb = self.embedding_model.encode(question, convert_to_tensor=True)

        metrics["semantic_similarity"] = util.cos_sim(gen_emb, gt_emb).item()
        metrics["answer_question_relevance"] = util.cos_sim(gen_emb, q_emb).item()

        if ROUGE_AVAILABLE:
            rouge_scores = self.rouge_scorer.score(ground_truth, generated_answer)
            metrics["rouge1_f"] = rouge_scores["rouge1"].fmeasure
            metrics["rouge2_f"] = rouge_scores["rouge2"].fmeasure
            metrics["rougeL_f"] = rouge_scores["rougeL"].fmeasure

        if BERT_SCORE_AVAILABLE:
            try:
                P, R, F1 = bert_score_fn(
                    [generated_answer], [ground_truth], lang="en", verbose=False,
                    device="cuda" if torch.cuda.is_available() else "cpu",
                )
                metrics["bert_score_precision"] = P.item()
                metrics["bert_score_recall"] = R.item()
                metrics["bert_score_f1"] = F1.item()
            except Exception as e:
                print(f"Warning: BERT Score calculation failed: {e}")

        return metrics

    def evaluate_sample(self, question: str, ground_truth: str, generated_answer: str,
                        retrieved_chunks: List[str], is_relevant: bool,
                        should_answer: bool) -> Dict[str, float]:
        """All metrics for a single QA pair, plus the abstention confusion-matrix flags."""
        metrics = {}
        metrics.update(self.calculate_retrieval_metrics(question, ground_truth, retrieved_chunks))
        metrics.update(self.calculate_answer_metrics(generated_answer, ground_truth, question))
        metrics["is_relevant"] = is_relevant
        metrics["should_answer"] = should_answer
        metrics["correct_abstention"] = (not is_relevant) and (not should_answer)
        metrics["incorrect_abstention"] = is_relevant and (not should_answer)
        metrics["hallucination"] = (not is_relevant) and should_answer
        return metrics


def load_evaluation_dataset(csv_path=EVAL_DATASET) -> pd.DataFrame:
    print(f"Loading evaluation dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} evaluation samples")
    return df


def run_rag_on_dataset(rag_system: RAGWithConfidence, df: pd.DataFrame) -> List[Dict]:
    """Query the RAG system once per row, capturing answers, contexts and confidence."""
    print("\nRunning RAG system on evaluation dataset...")
    results = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Querying RAG"):
        rag_result = rag_system.query(row["question"])
        results.append({
            "question": row["question"],
            "ground_truth": row["answer"],
            "answer": rag_result["answer"],
            "contexts": rag_result["retrieved_chunks"],
            "is_relevant": row["is_relevant"],
            "category": row["category"],
            "confidence_score": rag_result["confidence_score"],
            "retrieval_confidence": rag_result["retrieval_confidence"],
            "answer_confidence": rag_result["answer_confidence"],
            "should_answer": rag_result["should_answer"],
        })
    return results


def analyze_abstention_performance(results: List[Dict]) -> Dict:
    """Treat ``is_relevant`` as the label and ``should_answer`` as the prediction."""
    print("\nAnalyzing confidence-based abstention performance...")
    y_true = [r["is_relevant"] for r in results]
    y_pred = [r["should_answer"] for r in results]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )

    correct_answers = sum(r["is_relevant"] and r["should_answer"] for r in results)
    correct_abstentions = sum((not r["is_relevant"]) and (not r["should_answer"]) for r in results)
    incorrect_abstentions = sum(r["is_relevant"] and (not r["should_answer"]) for r in results)
    hallucinations = sum((not r["is_relevant"]) and r["should_answer"] for r in results)
    total = len(results)
    relevant = sum(y_true)

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "accuracy": (correct_answers + correct_abstentions) / total,
        "correct_answers": correct_answers,
        "correct_abstentions": correct_abstentions,
        "incorrect_abstentions": incorrect_abstentions,
        "false_negatives": incorrect_abstentions,
        "hallucinations": hallucinations,
        "false_positives": hallucinations,
        "total_samples": total,
        "relevant_samples": relevant,
        "irrelevant_samples": total - relevant,
    }


def _numeric_metric_columns(results_df: pd.DataFrame) -> List[str]:
    """Numeric metric columns, excluding the boolean abstention flags."""
    flags = {"is_relevant", "should_answer", "correct_abstention",
             "incorrect_abstention", "hallucination"}
    return [c for c in results_df.select_dtypes(include=[np.number]).columns if c not in flags]


def save_non_llm_results(results: List[Dict], abstention_metrics: Dict, output_dir=RESULTS_DIR):
    """Persist detailed results, per-category stats and an aggregate summary."""
    os.makedirs(output_dir, exist_ok=True)
    results_df = pd.DataFrame(results)
    numeric_cols = _numeric_metric_columns(results_df)

    results_df.to_csv(os.path.join(output_dir, "non_llm_detailed_results.csv"), index=False)

    overall_metrics = results_df[numeric_cols].mean().to_dict()
    overall_metrics.update(abstention_metrics)
    summary = {
        "overall_metrics": overall_metrics,
        "by_category": results_df.groupby("category")[numeric_cols].mean().to_dict(),
        "abstention_performance": abstention_metrics,
    }
    with open(os.path.join(output_dir, "non_llm_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    results_df.groupby("category")[numeric_cols].mean().to_csv(
        os.path.join(output_dir, "non_llm_category_stats.csv")
    )
    print(f"\nSaved non-LLM results to: {output_dir}")


def _print_non_llm_summary(results_df: pd.DataFrame, abstention_metrics: Dict):
    print("\n" + "=" * 80)
    print("NON-LLM EVALUATION RESULTS")
    print("=" * 80)

    print("\nRetrieval Quality:")
    retrieval_metrics = ["avg_q_to_ctx_similarity", "max_q_to_ctx_similarity",
                         "avg_gt_to_ctx_similarity", "max_gt_to_ctx_similarity", "retrieval_diversity"]
    if BM25_AVAILABLE:
        retrieval_metrics += ["avg_bm25_score", "max_bm25_score"]
    for metric in retrieval_metrics:
        if metric in results_df.columns:
            print(f"  {metric:30s}: {results_df[metric].mean():.3f}")

    print("\nAnswer Quality:")
    answer_metrics = ["semantic_similarity", "answer_question_relevance"]
    if ROUGE_AVAILABLE:
        answer_metrics += ["rouge1_f", "rouge2_f", "rougeL_f"]
    if BERT_SCORE_AVAILABLE:
        answer_metrics += ["bert_score_precision", "bert_score_recall", "bert_score_f1"]
    for metric in answer_metrics:
        if metric in results_df.columns:
            print(f"  {metric:30s}: {results_df[metric].mean():.3f}")

    print("\nConfidence & Abstention:")
    for label, key in [("Accuracy", "accuracy"), ("Precision", "precision"),
                       ("Recall", "recall"), ("F1 Score", "f1_score"),
                       ("Correct Answers", "correct_answers"),
                       ("Correct Abstentions", "correct_abstentions"),
                       ("Incorrect Abstentions (FN)", "incorrect_abstentions"),
                       ("Hallucinations (FP)", "hallucinations")]:
        value = abstention_metrics[key]
        print(f"  {label:30s}: {value:.3f}" if isinstance(value, float) else f"  {label:30s}: {value}")


def run_non_llm_evaluation(eval_df: pd.DataFrame):
    """Full non-LLM evaluation: query the RAG system and score every sample."""
    rag_system = load_rag_system()
    evaluator = NonLLMEvaluator()

    rag_results = run_rag_on_dataset(rag_system, eval_df)
    results = [
        {
            **evaluator.evaluate_sample(
                question=r["question"], ground_truth=r["ground_truth"],
                generated_answer=r["answer"], retrieved_chunks=r["contexts"],
                is_relevant=r["is_relevant"], should_answer=r["should_answer"],
            ),
            "question": r["question"], "category": r["category"],
            "confidence_score": r["confidence_score"],
            "retrieval_confidence": r["retrieval_confidence"],
            "answer_confidence": r["answer_confidence"],
        }
        for r in rag_results
    ]

    abstention_metrics = analyze_abstention_performance(results)
    _print_non_llm_summary(pd.DataFrame(results), abstention_metrics)
    save_non_llm_results(results, abstention_metrics)
    print("\nNon-LLM evaluation complete.")


def run_ragas_evaluation(eval_df: pd.DataFrame, gemini_api_key: str, output_dir=RESULTS_DIR):
    """LLM-as-judge evaluation via RAGAS + Gemini (optional; requires the ``ragas`` extra)."""
    try:
        from datasets import Dataset
        from langchain_google_genai import ChatGoogleGenerativeAI
        from ragas import evaluate
        from ragas.metrics import (answer_relevancy, context_precision,
                                    context_recall, faithfulness)
    except ImportError:
        print('RAGAS not installed. Run: pip install -e ".[ragas]"')
        return

    rag_system = load_rag_system()
    results = run_rag_on_dataset(rag_system, eval_df)

    dataset = Dataset.from_dict({
        "question": [r["question"] for r in results],
        "answer": [r["answer"] for r in results],
        "contexts": [r["contexts"] for r in results],
        "ground_truth": [r["ground_truth"] for r in results],
    })

    print("\nRunning RAGAS evaluation with Gemini (this uses the LLM judge and may take a while)...")
    from clinical_rag.rag import load_embedding_model
    ragas_results = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=gemini_api_key, temperature=0.0),
        embeddings=load_embedding_model(),
    )

    ragas_scores = ragas_results.to_pandas()
    for col, source in [("category", "category"), ("is_relevant", "is_relevant"),
                        ("confidence_score", "confidence_score"), ("should_answer", "should_answer")]:
        ragas_scores[col] = [r[source] for r in results]

    os.makedirs(output_dir, exist_ok=True)
    ragas_scores.to_csv(os.path.join(output_dir, "ragas_scores.csv"), index=False)
    category_stats = ragas_scores.groupby("category").agg({
        "faithfulness": "mean", "answer_relevancy": "mean",
        "context_precision": "mean", "context_recall": "mean", "confidence_score": "mean",
    }).round(3)
    category_stats.to_csv(os.path.join(output_dir, "ragas_category_stats.csv"))

    summary = {
        "overall_metrics": {
            metric: float(ragas_scores[metric].mean())
            for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
        },
        "by_category": category_stats.to_dict(),
        "total_samples": len(results),
        "relevant_samples": int(sum(r["is_relevant"] for r in results)),
        "unrelated_samples": int(sum(not r["is_relevant"] for r in results)),
    }
    summary["overall_metrics"]["avg_confidence"] = float(ragas_scores["confidence_score"].mean())
    with open(os.path.join(output_dir, "ragas_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 80)
    print("RAGAS EVALUATION RESULTS")
    print("=" * 80)
    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        print(f"  {metric:20s}: {ragas_scores[metric].mean():.3f}")
    print(f"\nSaved RAGAS results to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the Clinical RAG system.")
    parser.add_argument("--ragas", action="store_true",
                        help="Run LLM-as-judge RAGAS evaluation (needs a Gemini API key).")
    parser.add_argument("--api-key", default=None,
                        help="Gemini API key for --ragas (or set GEMINI_API_KEY).")
    parser.add_argument("--dataset", default=EVAL_DATASET, help="Path to the evaluation dataset CSV.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Evaluate only the first N samples (useful for a quick smoke test).")
    args = parser.parse_args()

    eval_df = load_evaluation_dataset(args.dataset)
    if args.limit:
        eval_df = eval_df.head(args.limit)
        print(f"Limiting evaluation to the first {len(eval_df)} samples.")

    if args.ragas:
        api_key = args.api_key or os.getenv("GEMINI_API_KEY")
        if not api_key:
            parser.error("RAGAS evaluation needs a Gemini API key: pass --api-key or set GEMINI_API_KEY.")
        run_ragas_evaluation(eval_df, api_key)
    else:
        run_non_llm_evaluation(eval_df)


if __name__ == "__main__":
    main()
