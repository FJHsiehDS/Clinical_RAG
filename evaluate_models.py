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

# ================== 配置 ==================
DATA_DIR = "/Users/volvol/NEU/courses/DS5500 Capstone/P2/disease_data"
VECTOR_STORE_PATH = "vectorstore/faiss_index"
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# 6 popular lightweight models for comparison
MODELS_TO_TEST = [
    "Qwen/Qwen2-1.5B-Instruct",
    "microsoft/phi-2",
    "google/gemma-2b-it",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "stabilityai/stablelm-2-zephyr-1_6b",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct"
]

# Test queries with ground truth information (10 questions)
TEST_QUERIES = [
    {
        "question": "肺炎怎么治疗",
        "expected_keywords": ["抗生素", "治疗", "药物"],
        "relevant_docs": ["Pneumonia.json"]
    },
    {
        "question": "糖尿病的症状有哪些",
        "expected_keywords": ["症状", "血糖", "口渴"],
        "relevant_docs": ["Diabetes.json"]
    },
    {
        "question": "如何预防高血压",
        "expected_keywords": ["预防", "血压", "饮食"],
        "relevant_docs": ["Hypertension.json"]
    },
    {
        "question": "阿尔茨海默病的早期症状",
        "expected_keywords": ["记忆", "症状", "认知"],
        "relevant_docs": ["Alzheimer's Disease.json"]
    },
    {
        "question": "哮喘发作时应该怎么办",
        "expected_keywords": ["哮喘", "治疗", "药物"],
        "relevant_docs": ["Asthma.json"]
    },
    {
        "question": "中风的主要危险因素是什么",
        "expected_keywords": ["中风", "危险", "因素"],
        "relevant_docs": ["Stroke.json"]
    },
    {
        "question": "抑郁症有哪些症状",
        "expected_keywords": ["抑郁", "症状", "情绪"],
        "relevant_docs": ["Depression.json"]
    },
    {
        "question": "肝硬化是如何引起的",
        "expected_keywords": ["肝硬化", "原因", "肝脏"],
        "relevant_docs": ["Cirrhosis.json"]
    },
    {
        "question": "骨质疏松症如何预防",
        "expected_keywords": ["骨质疏松", "预防", "钙"],
        "relevant_docs": ["Osteoporosis.json"]
    },
    {
        "question": "结核病的传播方式",
        "expected_keywords": ["结核", "传播", "空气"],
        "relevant_docs": ["Tuberculosis.json"]
    }
]

# ================== 数据加载 ==================
def load_all_json(data_dir):
    all_docs = []
    for filename in os.listdir(data_dir):
        if filename.endswith(".json"):
            path = os.path.join(data_dir, filename)
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for item in data:
                    section = item.get("section", "未知章节")
                    for content in item.get("content", []):
                        all_docs.append(f"文件: {filename}\n章节: {section}\n内容: {content}")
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

# ================== 评估指标 ==================
def calculate_recall_at_10(retrieved_docs, relevant_doc_names):
    """计算 Recall@10: 在前10个检索文档中找到相关文档的比例"""
    retrieved_files = set()
    for doc in retrieved_docs[:10]:
        # 从文档内容中提取文件名
        if "文件:" in doc.page_content:
            filename = doc.page_content.split("文件:")[1].split("\n")[0].strip()
            retrieved_files.add(filename)

    relevant_found = sum(1 for rel_doc in relevant_doc_names if rel_doc in retrieved_files)
    recall = relevant_found / len(relevant_doc_names) if relevant_doc_names else 0
    return recall

def calculate_answer_supported(answer, context):
    """计算答案支持度: 答案内容是否来自于上下文"""
    if not answer or not context:
        return 0.0

    # 简单的启发式方法: 检查答案中的关键短语是否出现在上下文中
    # 将答案分成短语(3-5个字符的片段)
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
    """计算上下文精确度: 检索到的文档中相关文档的比例"""
    if not retrieved_docs:
        return 0.0

    retrieved_files = []
    for doc in retrieved_docs:
        if "文件:" in doc.page_content:
            filename = doc.page_content.split("文件:")[1].split("\n")[0].strip()
            retrieved_files.append(filename)

    if not retrieved_files:
        return 0.0

    relevant_count = sum(1 for filename in retrieved_files if filename in relevant_doc_names)
    precision = relevant_count / len(retrieved_files)
    return precision

def calculate_top3_keyword_accuracy(answer, expected_keywords):
    """计算Top3关键词准确率: 答案中包含期望关键词的比例(只看前3个)"""
    if not answer or not expected_keywords:
        return 0.0

    # 只考虑前3个关键词
    top3_keywords = expected_keywords[:3]
    matches = sum(1 for keyword in top3_keywords if keyword in answer)
    accuracy = matches / len(top3_keywords)
    return accuracy

# ================== LLM 回答生成 ==================
def generate_answer(llm_pipe, context, query):
    """生成答案"""
    try:
        prompt = f"请根据以下资料简短回答问题：\n\n{context}\n\n问题：{query}\n\n请用简体中文简洁回答。"
        result = llm_pipe(prompt, max_new_tokens=256, do_sample=False)

        if isinstance(result, list) and len(result) > 0:
            answer = result[0]['generated_text']
            # 只保留答案部分(去掉prompt)
            if "请用简体中文简洁回答。" in answer:
                answer = answer.split("请用简体中文简洁回答。")[-1].strip()
            return answer
        return ""
    except Exception as e:
        print(f"Error generating answer: {e}")
        return ""

# ================== 模型评估 ==================
def evaluate_model(model_name, retriever, test_queries):
    """评估单个模型"""
    print(f"\n{'='*60}")
    print(f"评估模型: {model_name}")
    print(f"{'='*60}")

    try:
        # 加载模型
        print(f"正在加载模型...")
        llm_pipe = pipeline(
            "text-generation",
            model=model_name,
            device_map="auto",
            max_length=512,
            truncation=True
        )

        metrics = {
            'recall_at_10': [],
            'answer_supported': [],
            'context_precision': [],
            'top3_keyword_acc': []
        }

        # 对每个测试查询进行评估
        for test_query in tqdm(test_queries, desc="处理查询"):
            question = test_query['question']
            expected_keywords = test_query['expected_keywords']
            relevant_docs = test_query['relevant_docs']

            # 检索相关文档
            retrieved_docs = retriever.invoke(question, k=10)

            # 取前3个文档作为上下文
            context = "\n".join([d.page_content for d in retrieved_docs[:3]])

            # 生成答案
            answer = generate_answer(llm_pipe, context, question)

            # 计算指标
            recall_10 = calculate_recall_at_10(retrieved_docs, relevant_docs)
            ans_supported = calculate_answer_supported(answer, context)
            ctx_precision = calculate_context_precision(retrieved_docs[:3], relevant_docs)
            keyword_acc = calculate_top3_keyword_accuracy(answer, expected_keywords)

            metrics['recall_at_10'].append(recall_10)
            metrics['answer_supported'].append(ans_supported)
            metrics['context_precision'].append(ctx_precision)
            metrics['top3_keyword_acc'].append(keyword_acc)

        # 计算平均指标
        avg_metrics = {
            'Model': model_name.split('/')[-1],
            'Recall@10': np.mean(metrics['recall_at_10']),
            'Answer Supported': np.mean(metrics['answer_supported']),
            'Context Precision': np.mean(metrics['context_precision']),
            'Top3 Keyword Acc': np.mean(metrics['top3_keyword_acc'])
        }

        print(f"✅ 模型 {model_name} 评估完成")
        return avg_metrics

    except Exception as e:
        print(f"❌ 模型 {model_name} 评估失败: {e}")
        return {
            'Model': model_name.split('/')[-1],
            'Recall@10': 0.0,
            'Answer Supported': 0.0,
            'Context Precision': 0.0,
            'Top3 Keyword Acc': 0.0
        }

# ================== 主流程 ==================
def main():
    print("🧠 正在加载 HuggingFace Embeddings 模型...")
    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    )

    # 加载或构建知识库
    if os.path.exists(VECTOR_STORE_PATH):
        print("📚 加载已有知识库...")
        vectorstore = load_vectorstore(VECTOR_STORE_PATH, embedding_model)
    else:
        print("🔍 构建知识库...")
        docs = load_all_json(DATA_DIR)
        vectorstore = build_vectorstore(docs, embedding_model, VECTOR_STORE_PATH)

    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 10})

    # 评估所有模型
    results = []
    for model_name in MODELS_TO_TEST:
        result = evaluate_model(model_name, retriever, TEST_QUERIES)
        results.append(result)

        # 清理GPU内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 创建结果DataFrame
    df_results = pd.DataFrame(results)

    # 按平均性能排序
    df_results['Avg Score'] = df_results[['Recall@10', 'Answer Supported',
                                           'Context Precision', 'Top3 Keyword Acc']].mean(axis=1)
    df_results = df_results.sort_values('Avg Score', ascending=False)

    # 格式化数值
    for col in ['Recall@10', 'Answer Supported', 'Context Precision', 'Top3 Keyword Acc', 'Avg Score']:
        df_results[col] = df_results[col].apply(lambda x: f"{x:.4f}")

    # 打印结果表格
    print("\n" + "="*80)
    print("📊 模型评估结果汇总")
    print("="*80)
    print(tabulate(df_results, headers='keys', tablefmt='grid', showindex=False))

    # 保存结果到CSV
    output_file = "model_evaluation_results.csv"
    df_results.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\n💾 结果已保存到: {output_file}")

    # 找出最佳模型
    best_model = df_results.iloc[0]['Model']
    print(f"\n🏆 最佳模型: {best_model}")

    return df_results

if __name__ == "__main__":
    main()
