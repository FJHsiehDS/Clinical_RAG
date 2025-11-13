# RAG Medical Q&A System - Key Code Snippets

## 1. Load Disease Data

```python
# From run_rag.py lines 17-29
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
    print(f"✅ 已加载 {len(all_docs)} 条知识内容。")
    return all_docs
```

## 2. Initialize Embedding Model

```python
# From run_rag.py lines 61-65
print("🧠 正在加载 HuggingFace Embeddings 模型...")
embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_NAME,
    model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
)
```

**Where**: run_rag.py, line 61
**Model**: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
**Device**: Auto-selects CUDA or CPU

## 3. Build Vector Store (FAISS)

```python
# From run_rag.py lines 37-48
def build_vectorstore(docs, embedding_model, persist_path=None):
    print("🔢 正在计算文本向量嵌入...")
    texts = split_texts(docs)
    vectorstore = FAISS.from_documents(texts, embedding_model)
    if persist_path:
        os.makedirs(os.path.dirname(persist_path), exist_ok=True)
        vectorstore.save_local(persist_path)
        print(f"💾 向量数据库已保存到: {persist_path}")
    return vectorstore

def load_vectorstore(persist_path, embedding_model):
    return FAISS.load_local(persist_path, embedding_model, 
                           allow_dangerous_deserialization=True)
```

## 4. Configure Text Splitter

```python
# From run_rag.py lines 32-34
def split_texts(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    return splitter.create_documents(docs)
```

**Chunk Size**: 300 characters
**Overlap**: 50 characters (for context continuity)

## 5. Create Retriever

```python
# From run_rag.py line 76
retriever = vectorstore.as_retriever(
    search_type="similarity", 
    search_kwargs={"k": 3}
)
```

**Search Type**: Similarity-based
**K**: Retrieve top 3 documents

## 6. Load Language Model

```python
# From run_rag.py lines 79-80
print("🤖 正在加载本地语言模型...")
llm_pipe = pipeline("text-generation", 
                   model=LLM_MODEL_NAME, 
                   device_map="auto")
```

**Model**: Qwen/Qwen2-1.5B-Instruct
**Device**: Auto-selected

## 7. Generate Answer with Context

```python
# From run_rag.py lines 51-56
def generate_answer(llm_pipe, context, query):
    prompt = f"请根据以下资料回答问题：\n\n{context}\n\n问题：{query}\n\n请用简体中文回答。"
    result = llm_pipe(prompt, max_new_tokens=512)
    if isinstance(result, list):
        return result[0]['generated_text']
    return result
```

**Max Tokens**: 512
**Language**: Simplified Chinese prompt

## 8. Full RAG Pipeline

```python
# From run_rag.py lines 95-102 (simplified)
for query in test_queries:
    print(f"\n📝 问题: {query}")
    docs = retriever.invoke(query)           # Step 1: Retrieve
    context = "\n".join([d.page_content for d in docs])
    print(f"📚 找到 {len(docs)} 个相关文档片段")
    answer = generate_answer(llm_pipe, context, query)  # Step 2: Generate
    print(f"🧠 回答: {answer}\n")
```

## 9. Web Scraping Setup (RAG.ipynb Cell-1)

```python
# Headers for requests
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

# Disease URLs list
disease_pages = [
    ("Alzheimer's Disease", "https://www.mayoclinic.org/zh-hans/diseases-conditions/alzheimers-disease/symptoms-causes/syc-20350447"),
    ("Diabetes", "https://www.mayoclinic.org/zh-hans/diseases-conditions/diabetes/symptoms-causes/syc-20371444"),
    # ... 23 more diseases
]

def fetch_page(url):
    resp = requests.get(url, headers=headers, timeout=15)
    resp.encoding = resp.apparent_encoding
    resp.raise_for_status()
    return resp.text
```

**Rate Limiting**: 2-second delay between requests
**Timeout**: 15 seconds

## 10. HTML Parsing with BeautifulSoup

```python
# From RAG.ipynb Cell-1 (simplified)
from bs4 import BeautifulSoup, Tag
import re

soup = BeautifulSoup(html_text, "html.parser")

# Remove navigation/footer
for selector in ["footer", "nav", "header", "aside", "form"]:
    for tag in soup.find_all(selector):
        tag.decompose()

# Extract by headings
headings = article.find_all(["h1", "h2", "h3", "h4"])
for h in headings:
    section_name = h.get_text(strip=True)
    content_parts = []
    for elm in h.next_siblings:
        if isinstance(elm, Tag) and elm.name in ("p", "li"):
            text = elm.get_text(" ", strip=True)
            if text and len(text) > 15:
                content_parts.append(text)
    results.append({"section": section_name, "content": content_parts})
```

## 11. Evaluation Metric: Recall@10

```python
# From evaluate_models.py lines 114-125
def calculate_recall_at_10(retrieved_docs, relevant_doc_names):
    """计算 Recall@10: 在前10个检索文档中找到相关文档的比例"""
    retrieved_files = set()
    for doc in retrieved_docs[:10]:
        if "文件:" in doc.page_content:
            filename = doc.page_content.split("文件:")[1].split("\n")[0].strip()
            retrieved_files.add(filename)

    relevant_found = sum(1 for rel_doc in relevant_doc_names 
                        if rel_doc in retrieved_files)
    recall = relevant_found / len(relevant_doc_names) if relevant_doc_names else 0
    return recall
```

## 12. Evaluation Metric: Answer Supported

```python
# From evaluate_models.py lines 127-145
def calculate_answer_supported(answer, context):
    """计算答案支持度: 答案内容是否来自于上下文"""
    if not answer or not context:
        return 0.0

    # 检查答案中的短语是否出现在上下文中
    answer_phrases = []
    for i in range(len(answer) - 2):
        phrase = answer[i:i+3]
        if len(phrase.strip()) >= 3:
            answer_phrases.append(phrase)

    if not answer_phrases:
        return 0.0

    supported_phrases = sum(1 for phrase in answer_phrases 
                           if phrase in context)
    support_score = supported_phrases / len(answer_phrases)
    return support_score
```

## 13. Evaluation Metric: Context Precision

```python
# From evaluate_models.py lines 147-163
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

    relevant_count = sum(1 for filename in retrieved_files 
                        if filename in relevant_doc_names)
    precision = relevant_count / len(retrieved_files)
    return precision
```

## 14. Evaluation Metric: Top3 Keyword Accuracy

```python
# From evaluate_models.py lines 165-174
def calculate_top3_keyword_accuracy(answer, expected_keywords):
    """计算Top3关键词准确率: 答案中包含期望关键词的比例(只看前3个)"""
    if not answer or not expected_keywords:
        return 0.0

    # 只考虑前3个关键词
    top3_keywords = expected_keywords[:3]
    matches = sum(1 for keyword in top3_keywords if keyword in answer)
    accuracy = matches / len(top3_keywords)
    return accuracy
```

## 15. Model Evaluation Loop

```python
# From evaluate_models.py lines 195-265 (simplified)
def evaluate_model(model_name, retriever, test_queries):
    """评估单个模型"""
    print(f"\n{'='*60}\n评估模型: {model_name}\n{'='*60}")

    try:
        # 加载模型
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
        for test_query in test_queries:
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
```

## 16. Results Table Output

```python
# From evaluate_models.py lines 297-312
df_results = pd.DataFrame(results)

# 按平均性能排序
df_results['Avg Score'] = df_results[['Recall@10', 'Answer Supported',
                                       'Context Precision', 'Top3 Keyword Acc']].mean(axis=1)
df_results = df_results.sort_values('Avg Score', ascending=False)

# 格式化数值
for col in ['Recall@10', 'Answer Supported', 'Context Precision', 
            'Top3 Keyword Acc', 'Avg Score']:
    df_results[col] = df_results[col].apply(lambda x: f"{x:.4f}")

# 打印结果表格
print(tabulate(df_results, headers='keys', tablefmt='grid', showindex=False))

# 保存结果到CSV
output_file = "model_evaluation_results.csv"
df_results.to_csv(output_file, index=False, encoding='utf-8-sig')
```

## 17. Device Detection

```python
# From all scripts
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Or let device_map="auto" handle it (recommended)
llm_pipe = pipeline("text-generation", 
                   model=model_name, 
                   device_map="auto")  # Auto-selects: CUDA, MPS, or CPU
```

## 18. Configuration Constants (run_rag.py)

```python
# Lines 11-14
DATA_DIR = "/Users/volvol/NEU/courses/DS5500 Capstone/P2/disease_data"
VECTOR_STORE_PATH = "vectorstore/faiss_index"
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"
```

## 19. Configuration Constants (evaluate_models.py)

```python
# Lines 21-28
MODELS_TO_TEST = [
    "Qwen/Qwen2-1.5B-Instruct",
    "microsoft/phi-2",
    "google/gemma-2b-it",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "stabilityai/stablelm-2-zephyr-1_6b",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct"
]
```

## 20. Test Query Structure

```python
# From evaluate_models.py lines 31-82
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
    # ... 8 more queries
]
```

---

## Quick Command Reference

```bash
# Quick evaluation (3 models, 15-20 min)
python3 evaluate_models_quick.py

# Full evaluation (6 models, 40-60 min)
python3 evaluate_models.py

# Standalone RAG
python3 run_rag.py

# Check results
cat model_evaluation_results.csv
```

---

Generated: 2025-11-11
