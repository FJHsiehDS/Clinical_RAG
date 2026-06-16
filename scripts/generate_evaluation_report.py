"""Render the JSON/CSV outputs in ``results/`` into a human-readable Markdown report.

Reads whatever evaluation artifacts are present (non-LLM and/or RAGAS) and writes
``results/evaluation_report.md``.
"""

import json
import os
from typing import Dict, Optional

import pandas as pd

from clinical_rag import RESULTS_DIR


def load_json(filepath: str) -> Optional[Dict]:
    if os.path.exists(filepath):
        with open(filepath) as f:
            return json.load(f)
    return None


def load_csv(filepath: str) -> Optional[pd.DataFrame]:
    return pd.read_csv(filepath) if os.path.exists(filepath) else None


def generate_markdown_report(ragas_summary, non_llm_summary, ragas_category_stats,
                             non_llm_category_stats, output_path):
    lines = ["# RAG System Evaluation Report", "\n---\n"]

    lines.append("## Overview")
    lines.append("\nEvaluation of a confidence-scored RAG system for medical question answering "
                 "across 7 disease categories. Two evaluation tracks are reported when available: "
                 "objective non-LLM metrics and LLM-as-judge RAGAS metrics.")
    lines.append("\n---\n")

    summary = ragas_summary or non_llm_summary
    if summary:
        lines.append("## Dataset")
        lines.append(f"\n- Total samples: {summary.get('total_samples', 'N/A')}")
        lines.append(f"- Relevant (in-scope): {summary.get('relevant_samples', 'N/A')}")
        lines.append(f"- Unrelated (out-of-scope): "
                     f"{summary.get('unrelated_samples', summary.get('total_samples', 0) - summary.get('relevant_samples', 0))}")
        lines.append("\n---\n")

    if ragas_summary:
        overall = ragas_summary.get("overall_metrics", {})
        lines.append("## RAGAS Evaluation (LLM-as-judge)")
        lines.append("\n| Metric | Score | Description |")
        lines.append("|--------|-------|-------------|")
        lines.append(f"| Faithfulness | {overall.get('faithfulness', 0):.3f} | Factual consistency of answer with retrieved context |")
        lines.append(f"| Answer Relevancy | {overall.get('answer_relevancy', 0):.3f} | How well the answer addresses the question |")
        lines.append(f"| Context Precision | {overall.get('context_precision', 0):.3f} | Ranking quality of retrieved contexts |")
        lines.append(f"| Context Recall | {overall.get('context_recall', 0):.3f} | Coverage of ground truth in retrieved context |")
        if ragas_category_stats is not None:
            lines.append("\n### By category")
            lines.append("\n| Category | Faithfulness | Answer Relevancy | Context Precision | Context Recall |")
            lines.append("|----------|--------------|------------------|-------------------|----------------|")
            for category in ragas_category_stats.index:
                row = ragas_category_stats.loc[category]
                lines.append(f"| {category} | {row.get('faithfulness', 0):.3f} | "
                             f"{row.get('answer_relevancy', 0):.3f} | {row.get('context_precision', 0):.3f} | "
                             f"{row.get('context_recall', 0):.3f} |")
        lines.append("\n---\n")

    if non_llm_summary:
        overall = non_llm_summary.get("overall_metrics", {})
        lines.append("## Non-LLM Evaluation (objective metrics)")

        lines.append("\n### Retrieval quality")
        lines.append("\n| Metric | Score |")
        lines.append("|--------|-------|")
        lines.append(f"| Avg Q-to-Context Similarity | {overall.get('avg_q_to_ctx_similarity', 0):.3f} |")
        lines.append(f"| Avg GT-to-Context Similarity | {overall.get('avg_gt_to_ctx_similarity', 0):.3f} |")
        lines.append(f"| Retrieval Diversity | {overall.get('retrieval_diversity', 0):.3f} |")
        if "avg_bm25_score" in overall:
            lines.append(f"| Avg BM25 Score | {overall.get('avg_bm25_score', 0):.3f} |")

        lines.append("\n### Answer quality")
        lines.append("\n| Metric | Score |")
        lines.append("|--------|-------|")
        lines.append(f"| Semantic Similarity | {overall.get('semantic_similarity', 0):.3f} |")
        lines.append(f"| Answer-Question Relevance | {overall.get('answer_question_relevance', 0):.3f} |")
        if "rouge1_f" in overall:
            lines.append(f"| ROUGE-1 F1 | {overall.get('rouge1_f', 0):.3f} |")
            lines.append(f"| ROUGE-L F1 | {overall.get('rougeL_f', 0):.3f} |")
        if "bert_score_f1" in overall:
            lines.append(f"| BERTScore F1 | {overall.get('bert_score_f1', 0):.3f} |")

        abstention = non_llm_summary.get("abstention_performance", {})
        lines.append("\n### Confidence-based abstention")
        lines.append("\n| Metric | Value | Description |")
        lines.append("|--------|-------|-------------|")
        lines.append(f"| Accuracy | {abstention.get('accuracy', 0):.3f} | Answering in-scope, abstaining out-of-scope |")
        lines.append(f"| Precision | {abstention.get('precision', 0):.3f} | When it answers, how often is it in-scope |")
        lines.append(f"| Recall | {abstention.get('recall', 0):.3f} | Of in-scope questions, how many it answered |")
        lines.append(f"| F1 Score | {abstention.get('f1_score', 0):.3f} | Harmonic mean of precision and recall |")
        lines.append(f"| Correct Answers | {abstention.get('correct_answers', 0)} | In-scope questions answered |")
        lines.append(f"| Correct Abstentions | {abstention.get('correct_abstentions', 0)} | Out-of-scope questions rejected |")
        lines.append(f"| Incorrect Abstentions (FN) | {abstention.get('incorrect_abstentions', 0)} | In-scope questions wrongly rejected |")
        lines.append(f"| Hallucinations (FP) | {abstention.get('hallucinations', 0)} | Out-of-scope questions wrongly answered |")
        lines.append("\n---\n")

    lines.append("*Generated by scripts/generate_evaluation_report.py.*")

    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Evaluation report written to: {output_path}")


def main():
    print("Generating evaluation report...")
    ragas_summary = load_json(os.path.join(RESULTS_DIR, "ragas_summary.json"))
    ragas_category_stats = load_csv(os.path.join(RESULTS_DIR, "ragas_category_stats.csv"))
    non_llm_summary = load_json(os.path.join(RESULTS_DIR, "non_llm_summary.json"))
    non_llm_category_stats = load_csv(os.path.join(RESULTS_DIR, "non_llm_category_stats.csv"))

    if not (ragas_summary or non_llm_summary):
        print("No evaluation results found in results/. Run: python -m clinical_rag.evaluate")
        return

    generate_markdown_report(
        ragas_summary, non_llm_summary, ragas_category_stats, non_llm_category_stats,
        output_path=os.path.join(RESULTS_DIR, "evaluation_report.md"),
    )


if __name__ == "__main__":
    main()
