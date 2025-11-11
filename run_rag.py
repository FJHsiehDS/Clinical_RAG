import os
import json
import torch
from tqdm import tqdm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import pipeline

# ================== 配置 ==================
DATA_DIR = "/Users/volvol/NEU/courses/DS5500 Capstone/P2/disease_data"  # JSON 文件夹 - Updated for local path
VECTOR_STORE_PATH = "vectorstore/faiss_index"
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"  # 可换 ChatGLM3、Baichuan2、InternLM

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
    print(f"✅ 已加载 {len(all_docs)} 条知识内容。")
    return all_docs

# ================== 文本切分 ==================
def split_texts(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    return splitter.create_documents(docs)

# ================== 构建向量库 ==================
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
    return FAISS.load_local(persist_path, embedding_model, allow_dangerous_deserialization=True)

# ================== 本地 LLM 回答 ==================
def generate_answer(llm_pipe, context, query):
    prompt = f"请根据以下资料回答问题：\n\n{context}\n\n问题：{query}\n\n请用简体中文回答。"
    result = llm_pipe(prompt, max_new_tokens=512)
    if isinstance(result, list):
        return result[0]['generated_text']
    return result

# ================== 主流程 ==================
def main():
    # ---- 加载嵌入模型 ----
    print("🧠 正在加载 HuggingFace Embeddings 模型...")
    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    )

    # ---- 加载或构建知识库 ----
    if os.path.exists(VECTOR_STORE_PATH):
        print("📚 检测到已有知识库，加载中...")
        vectorstore = load_vectorstore(VECTOR_STORE_PATH, embedding_model)
    else:
        print("🔍 构建知识库中...")
        docs = load_all_json(DATA_DIR)
        vectorstore = build_vectorstore(docs, embedding_model, VECTOR_STORE_PATH)

    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})

    # ---- 加载本地语言模型 ----
    print("🤖 正在加载本地语言模型...")
    llm_pipe = pipeline("text-generation", model=LLM_MODEL_NAME, device_map="auto")

    print("\n💬 知识库已准备完毕，可以提问了！（输入 '退出' 结束）\n")

    # ---- 测试查询 ----
    test_queries = [
        "肺炎怎么治疗",
        "糖尿病的症状有哪些",
        "如何预防高血压"
    ]

    print("=" * 60)
    print("运行测试查询...")
    print("=" * 60)

    for query in test_queries:
        print(f"\n📝 问题: {query}")
        docs = retriever.invoke(query)
        context = "\n".join([d.page_content for d in docs])
        print(f"📚 找到 {len(docs)} 个相关文档片段")
        answer = generate_answer(llm_pipe, context, query)
        print(f"🧠 回答: {answer}\n")
        print("-" * 60)

    print("\n✅ 测试完成！")

if __name__ == "__main__":
    main()
