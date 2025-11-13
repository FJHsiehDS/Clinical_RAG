import os
import json
import torch
from tqdm import tqdm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import pipeline

# ================== Configuration ==================
DATA_DIR = "/Users/volvol/NEU/courses/DS5500 Capstone/P2/disease_data"  # JSON folder - Updated for local path
VECTOR_STORE_PATH = "vectorstore/faiss_index"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # English-specific embedding model
LLM_MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"  # Can be replaced with other models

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
    print(f"✅ Loaded {len(all_docs)} knowledge entries.")
    return all_docs

# ================== Text Splitting ==================
def split_texts(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    return splitter.create_documents(docs)

# ================== Build Vector Store ==================
def build_vectorstore(docs, embedding_model, persist_path=None):
    print("🔢 Computing text embeddings...")
    texts = split_texts(docs)
    vectorstore = FAISS.from_documents(texts, embedding_model)
    if persist_path:
        os.makedirs(os.path.dirname(persist_path), exist_ok=True)
        vectorstore.save_local(persist_path)
        print(f"💾 Vector database saved to: {persist_path}")
    return vectorstore

def load_vectorstore(persist_path, embedding_model):
    return FAISS.load_local(persist_path, embedding_model, allow_dangerous_deserialization=True)

# ================== Local LLM Answer Generation ==================
def generate_answer(llm_pipe, context, query):
    prompt = f"Based on the following information, answer the question:\n\n{context}\n\nQuestion: {query}\n\nPlease provide a concise answer in English."
    result = llm_pipe(prompt, max_new_tokens=512)
    if isinstance(result, list):
        return result[0]['generated_text']
    return result

# ================== Main Pipeline ==================
def main():
    # ---- Load embedding model ----
    print("🧠 Loading HuggingFace Embeddings model...")
    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    )

    # ---- Load or build knowledge base ----
    if os.path.exists(VECTOR_STORE_PATH):
        print("📚 Detected existing knowledge base, loading...")
        vectorstore = load_vectorstore(VECTOR_STORE_PATH, embedding_model)
    else:
        print("🔍 Building knowledge base...")
        docs = load_all_json(DATA_DIR)
        vectorstore = build_vectorstore(docs, embedding_model, VECTOR_STORE_PATH)

    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})

    # ---- Load local language model ----
    print("🤖 Loading local language model...")
    llm_pipe = pipeline("text-generation", model=LLM_MODEL_NAME, device_map="auto")

    print("\n💬 Knowledge base ready! You can ask questions now. (Type 'quit' to exit)\n")

    # ---- Test queries ----
    test_queries = [
        "How to treat pneumonia",
        "What are the symptoms of diabetes",
        "How to prevent high blood pressure"
    ]

    print("=" * 60)
    print("Running test queries...")
    print("=" * 60)

    for query in test_queries:
        print(f"\n📝 Question: {query}")
        docs = retriever.invoke(query)
        context = "\n".join([d.page_content for d in docs])
        print(f"📚 Found {len(docs)} relevant document chunks")
        answer = generate_answer(llm_pipe, context, query)
        print(f"🧠 Answer: {answer}\n")
        print("-" * 60)

    print("\n✅ Testing complete!")

if __name__ == "__main__":
    main()
