import os
import json
import torch
import pandas as pd
from tqdm import tqdm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import pipeline
from tabulate import tabulate
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ================== Configuration ==================
DATA_DIR = "/Users/volvol/NEU/courses/DS5500 Capstone/P2/disease_data"
VECTOR_STORE_PATH = "vectorstore/faiss_index"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # English-specific embedding model

# Quick test with 3 small models (you can expand to 6 later)
MODELS_TO_TEST = [
    "Qwen/Qwen2-1.5B-Instruct",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct"
]

# Test queries with ground truth information (10 questions in English)
TEST_QUERIES = [
    {
        "question": "How to treat pneumonia",
        "expected_keywords": ["antibiotics", "treatment", "medication"],
        "relevant_docs": ["Pneumonia.json"]
    },
    {
        "question": "What are the symptoms of diabetes",
        "expected_keywords": ["symptoms", "blood sugar", "thirst"],
        "relevant_docs": ["Diabetes.json"]
    },
    {
        "question": "How to prevent high blood pressure",
        "expected_keywords": ["prevent", "blood pressure", "diet"],
        "relevant_docs": ["Hypertension.json"]
    },
    {
        "question": "What are the early symptoms of Alzheimer's disease",
        "expected_keywords": ["memory", "symptoms", "cognitive"],
        "relevant_docs": ["Alzheimer's Disease.json"]
    },
    {
        "question": "What to do during an asthma attack",
        "expected_keywords": ["asthma", "treatment", "medication"],
        "relevant_docs": ["Asthma.json"]
    },
    {
        "question": "What are the main risk factors for stroke",
        "expected_keywords": ["stroke", "risk", "factors"],
        "relevant_docs": ["Stroke.json"]
    },
    {
        "question": "What are the symptoms of depression",
        "expected_keywords": ["depression", "symptoms", "mood"],
        "relevant_docs": ["Depression.json"]
    },
    {
        "question": "What causes cirrhosis",
        "expected_keywords": ["cirrhosis", "causes", "liver"],
        "relevant_docs": ["Cirrhosis.json"]
    },
    {
        "question": "How to prevent osteoporosis",
        "expected_keywords": ["osteoporosis", "prevent", "calcium"],
        "relevant_docs": ["Osteoporosis.json"]
    },
    {
        "question": "How does tuberculosis spread",
        "expected_keywords": ["tuberculosis", "transmission", "airborne"],
        "relevant_docs": ["Tuberculosis.json"]
    }
]

# ================== Data Loading ==================
def load_all_json(data_dir):
    all_docs = []
    for filename in os.listdir(data_dir):
        if filename.endswith(".json"):
            path = os.path.join(data_dir, filename)
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for item in data:
                    section = item.get("section", "Unknown Section")
                    for content in item.get("content", []):
                        all_docs.append(f"File: {filename}\nSection: {section}\nContent: {content}")
    return all_docs

def split_texts(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    return splitter.create_documents(docs)

def build_vectorstore(docs, embedding_model, persist_path=None):
    texts = split_texts(docs)
    vectorstore = FAISS.from_documents(texts, embedding_model)
    if persist_path:
        os.makedirs(os.path.dirname(persist_path), exist_ok=True)
        vectorstore.save_local(persist_path)
    return vectorstore

def load_vectorstore(persist_path, embedding_model):
    return FAISS.load_local(persist_path, embedding_model, allow_dangerous_deserialization=True)

# ================== Evaluation Metrics ==================
def calculate_recall_at_10(retrieved_docs, relevant_doc_names):
    """Calculate Recall@10"""
    retrieved_files = set()
    for doc in retrieved_docs[:10]:
        if "File:" in doc.page_content:
            filename = doc.page_content.split("File:")[1].split("\n")[0].strip()
            retrieved_files.add(filename)

    relevant_found = sum(1 for rel_doc in relevant_doc_names if rel_doc in retrieved_files)
    recall = relevant_found / len(relevant_doc_names) if relevant_doc_names else 0
    return recall

def calculate_answer_supported(answer, context):
    """Calculate answer support"""
    if not answer or not context:
        return 0.0

    # Check if answer phrases appear in context
    answer_phrases = []
    for i in range(len(answer) - 2):
        phrase = answer[i:i+3]
        if len(phrase.strip()) >= 3:
            answer_phrases.append(phrase)

    if not answer_phrases:
        return 0.0

    supported_phrases = sum(1 for phrase in answer_phrases if phrase in context)
    support_score = supported_phrases / len(answer_phrases)
    return support_score

def calculate_context_precision(retrieved_docs, relevant_doc_names):
    """Calculate context precision"""
    if not retrieved_docs:
        return 0.0

    retrieved_files = []
    for doc in retrieved_docs:
        if "File:" in doc.page_content:
            filename = doc.page_content.split("File:")[1].split("\n")[0].strip()
            retrieved_files.append(filename)

    if not retrieved_files:
        return 0.0

    relevant_count = sum(1 for filename in retrieved_files if filename in relevant_doc_names)
    precision = relevant_count / len(retrieved_files)
    return precision

def calculate_top3_keyword_accuracy(answer, expected_keywords):
    """Calculate Top3 keyword accuracy"""
    if not answer or not expected_keywords:
        return 0.0

    top3_keywords = expected_keywords[:3]
    matches = sum(1 for keyword in top3_keywords if keyword.lower() in answer.lower())
    accuracy = matches / len(top3_keywords)
    return accuracy

# ================== LLM Answer Generation ==================
def generate_answer(llm_pipe, context, query):
    """Generate answer"""
    try:
        prompt = f"Based on the following information, provide a brief answer to the question:\n\n{context}\n\nQuestion: {query}\n\nPlease provide a concise answer in English."
        result = llm_pipe(prompt, max_new_tokens=200, do_sample=False, pad_token_id=llm_pipe.tokenizer.eos_token_id)

        if isinstance(result, list) and len(result) > 0:
            answer = result[0]['generated_text']
            # Keep only the answer part
            if "Please provide a concise answer in English." in answer:
                answer = answer.split("Please provide a concise answer in English.")[-1].strip()
            return answer
        return ""
    except Exception as e:
        print(f"  ⚠️  Error generating answer: {str(e)[:50]}")
        return ""

# ================== Model Evaluation ==================
def evaluate_model(model_name, retriever, test_queries):
    """Evaluate a single model"""
    print(f"\n{'='*70}")
    print(f"📊 Evaluating model: {model_name}")
    print(f"{'='*70}")

    try:
        # Load model
        print(f"  🔄 Loading model...")
        llm_pipe = pipeline(
            "text-generation",
            model=model_name,
            device_map="auto",
            max_length=512,
            truncation=True,
            trust_remote_code=True
        )
        print(f"  ✅ Model loaded successfully")

        metrics = {
            'recall_at_10': [],
            'answer_supported': [],
            'context_precision': [],
            'top3_keyword_acc': []
        }

        # Evaluate each test query
        for idx, test_query in enumerate(test_queries, 1):
            print(f"  📝 Processing query {idx}/{len(test_queries)}: {test_query['question'][:20]}...")

            question = test_query['question']
            expected_keywords = test_query['expected_keywords']
            relevant_docs = test_query['relevant_docs']

            # Retrieve relevant documents
            retrieved_docs = retriever.invoke(question)

            # Take top 3 documents as context
            context = "\n".join([d.page_content[:200] for d in retrieved_docs[:3]])

            # Generate answer
            answer = generate_answer(llm_pipe, context, question)

            # Calculate metrics
            recall_10 = calculate_recall_at_10(retrieved_docs, relevant_docs)
            ans_supported = calculate_answer_supported(answer, context)
            ctx_precision = calculate_context_precision(retrieved_docs[:3], relevant_docs)
            keyword_acc = calculate_top3_keyword_accuracy(answer, expected_keywords)

            metrics['recall_at_10'].append(recall_10)
            metrics['answer_supported'].append(ans_supported)
            metrics['context_precision'].append(ctx_precision)
            metrics['top3_keyword_acc'].append(keyword_acc)

        # Calculate average metrics
        avg_metrics = {
            'Model': model_name.split('/')[-1],
            'Recall@10': round(np.mean(metrics['recall_at_10']), 4),
            'Answer Supported': round(np.mean(metrics['answer_supported']), 4),
            'Context Precision': round(np.mean(metrics['context_precision']), 4),
            'Top3 Keyword Acc': round(np.mean(metrics['top3_keyword_acc']), 4)
        }

        print(f"  ✅ Model evaluation completed")

        # Clean up model
        del llm_pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return avg_metrics

    except Exception as e:
        print(f"  ❌ Model evaluation failed: {str(e)[:100]}")
        return {
            'Model': model_name.split('/')[-1],
            'Recall@10': 0.0,
            'Answer Supported': 0.0,
            'Context Precision': 0.0,
            'Top3 Keyword Acc': 0.0
        }

# ================== Main Pipeline ==================
def main():
    print("="*70)
    print("🚀 RAG Model Evaluation System")
    print("="*70)

    print("\n🧠 Loading Embedding model...")
    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    )

    # Load or build knowledge base
    if os.path.exists(VECTOR_STORE_PATH):
        print("📚 Loading existing knowledge base...")
        vectorstore = load_vectorstore(VECTOR_STORE_PATH, embedding_model)
    else:
        print("🔍 Building knowledge base...")
        docs = load_all_json(DATA_DIR)
        vectorstore = build_vectorstore(docs, embedding_model, VECTOR_STORE_PATH)

    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 10})
    print(f"✅ Knowledge base ready\n")

    # Evaluate all models
    results = []
    for model_name in MODELS_TO_TEST:
        result = evaluate_model(model_name, retriever, TEST_QUERIES)
        results.append(result)

    # Create results DataFrame
    df_results = pd.DataFrame(results)

    # Calculate average score
    df_results['Avg Score'] = df_results[['Recall@10', 'Answer Supported',
                                           'Context Precision', 'Top3 Keyword Acc']].mean(axis=1).round(4)

    # Sort by average performance
    df_results = df_results.sort_values('Avg Score', ascending=False)

    # Print results table
    print("\n" + "="*80)
    print("📊 Model Evaluation Results Summary")
    print("="*80 + "\n")
    print(tabulate(df_results, headers='keys', tablefmt='grid', showindex=False))

    # Save results to CSV
    output_file = "model_evaluation_results.csv"
    df_results.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\n💾 Results saved to: {output_file}")

    # Find best model
    best_model = df_results.iloc[0]['Model']
    best_score = df_results.iloc[0]['Avg Score']
    print(f"\n🏆 Best model: {best_model} (Average score: {best_score})")

    return df_results

if __name__ == "__main__":
    main()
