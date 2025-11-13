# RAG Medical Q&A System - Codebase Overview

## Project Summary
This is a **Retrieval-Augmented Generation (RAG) system for medical questions in Chinese** that uses local language models to answer medical queries based on disease information sourced from Mayo Clinic. The system evaluates multiple lightweight language models on their ability to provide accurate, contextually-grounded medical information.

---

## 1. Project Structure

```
/Users/volvol/NEU/courses/DS5500 Capstone/P2/
├── RAG.ipynb                          # Main Jupyter notebook (all-in-one)
├── run_rag.py                         # Standalone RAG execution script
├── evaluate_models.py                 # Full evaluation (6 models)
├── evaluate_models_quick.py           # Quick evaluation (3 models)
├── EVALUATION_README.md               # Evaluation documentation
├── UPDATE_SUMMARY.md                  # Change log
├── disease_data/                      # Disease JSON files (25 diseases)
│   ├── Pneumonia.json
│   ├── Diabetes.json
│   ├── Hypertension.json
│   ├── Alzheimer's Disease.json
│   ├── ... (21 more disease files)
│   └── Tuberculosis.json
├── vectorstore/
│   └── faiss_index/                   # FAISS vector store (persistent)
│       ├── index.faiss
│       └── index.pkl
└── model_evaluation_results.csv       # Output: evaluation results table
```

---

## 2. Scripts and Their Purposes

### 2.1 RAG.ipynb (Main Notebook - 3021 lines)
**Location**: `/Users/volvol/NEU/courses/DS5500 Capstone/P2/RAG.ipynb`

**Purpose**: Complete end-to-end RAG pipeline with web scraping and evaluation

**Main Components**:
1. **Cell-1: Web Scraping Module**
   - Scrapes disease data from Mayo Clinic Chinese URLs
   - Extracts content organized by medical sections
   - Saves to JSON files in `disease_data/` directory

2. **Cell-5: Core RAG System**
   - Loads and prepares knowledge base
   - Builds/loads FAISS vector store
   - Runs LLM inference with retrieved context
   - Executes 3 test queries

3. **Cell-6: Evaluation Cell**
   - Runs comprehensive evaluation of models
   - Currently empty but should contain evaluation code

### 2.2 run_rag.py (Standalone RAG Script)
**Location**: `/Users/volvol/NEU/courses/DS5500 Capstone/P2/run_rag.py`

**Purpose**: Simplified version of RAG.ipynb for quick execution

**Key Functions**:
- `load_all_json()`: Loads disease data from JSON files
- `split_texts()`: Chunks documents for embedding
- `build_vectorstore()`: Creates FAISS vector database
- `load_vectorstore()`: Loads cached vector store
- `generate_answer()`: Generates LLM responses
- `main()`: Orchestrates the pipeline

**Test Queries**: 3 medical questions in Chinese
- "肺炎怎么治疗" (How to treat pneumonia)
- "糖尿病的症状有哪些" (What are diabetes symptoms)
- "如何预防高血压" (How to prevent hypertension)

### 2.3 evaluate_models.py (Full Evaluation)
**Location**: `/Users/volvol/NEU/courses/DS5500 Capstone/P2/evaluate_models.py`

**Purpose**: Comprehensive evaluation of 6 language models

**Test Set**: 10 medical questions with ground truth

**Models Tested**:
1. Qwen/Qwen2-1.5B-Instruct
2. microsoft/phi-2
3. google/gemma-2b-it
4. TinyLlama/TinyLlama-1.1B-Chat-v1.0
5. stabilityai/stablelm-2-zephyr-1_6b
6. HuggingFaceTB/SmolLM2-1.7B-Instruct

**Evaluation Metrics**:
- **Recall@10**: % of relevant documents found in top 10
- **Answer Supported**: % of answer phrases found in context
- **Context Precision**: % of retrieved docs that are relevant
- **Top3 Keyword Accuracy**: % of expected keywords in answer
- **Average Score**: Mean of all 4 metrics

**Output**: `model_evaluation_results.csv` with detailed metrics

### 2.4 evaluate_models_quick.py (Quick Evaluation)
**Location**: `/Users/volvol/NEU/courses/DS5500 Capstone/P2/evaluate_models_quick.py`

**Purpose**: Fast evaluation for testing/development

**Models Tested** (3 models):
1. Qwen/Qwen2-1.5B-Instruct
2. TinyLlama/TinyLlama-1.1B-Chat-v1.0
3. HuggingFaceTB/SmolLM2-1.7B-Instruct

**Test Set**: Same 10 questions as full evaluation

**Optimizations**:
- Only 3 models instead of 6
- Reduced context window (200 chars instead of full)
- Lower max_new_tokens (200 vs 256)
- Faster execution time

---

## 3. Web Scraping Configuration

### Data Source
**Website**: Mayo Clinic Chinese Medical Portal
**Base URL**: `https://www.mayoclinic.org/zh-hans/diseases-conditions/`

### 25 Diseases Scraped
The system scrapes information for these 25 diseases:

| # | Disease | URL |
|---|---------|-----|
| 1 | Alzheimer's Disease | `/alzheimers-disease/symptoms-causes/syc-20350447` |
| 2 | Tuberculosis | `/tuberculosis/symptoms-causes/syc-20351250` |
| 3 | Diabetes | `/diabetes/symptoms-causes/syc-20371444` |
| 4 | Hypertension | `/high-blood-pressure/symptoms-causes/syc-20373410` |
| 5 | Asthma | `/asthma/symptoms-causes/syc-20369653` |
| 6 | Parkinson's Disease | `/parkinsons-disease/symptoms-causes/syc-20376055` |
| 7 | Hepatitis B | `/hepatitis-b/symptoms-causes/syc-20366802` |
| 8 | Hepatitis C | `/hepatitis-c/symptoms-causes/syc-20354278` |
| 9 | Lung Cancer | `/lung-cancer/symptoms-causes/syc-20374620` |
| 10 | Breast Cancer | `/breast-cancer/symptoms-causes/syc-20352470` |
| 11 | Prostate Cancer | `/prostate-cancer/symptoms-causes/syc-20353087` |
| 12 | Colorectal Cancer | `/colon-cancer/symptoms-causes/syc-20353669` |
| 13 | Cirrhosis | `/cirrhosis/symptoms-causes/syc-20351487` |
| 14 | Osteoporosis | `/osteoporosis/symptoms-causes/syc-20351968` |
| 15 | Arthritis | `/arthritis/symptoms-causes/syc-20350772` |
| 16 | COPD | `/copd/symptoms-causes/syc-20353679` |
| 17 | Stroke | `/stroke/symptoms-causes/syc-20350113` |
| 18 | Depression | `/depression/symptoms-causes/syc-20356007` |
| 19 | Anxiety Disorder | `/anxiety/symptoms-causes/syc-20350961` |
| 20 | Migraine | `/migraine/symptoms-causes/syc-20360201` |
| 21 | Epilepsy | `/epilepsy/symptoms-causes/syc-20350093` |
| 22 | Pneumonia | `/pneumonia/symptoms-causes/syc-20354204` |
| 23 | Kidney Failure | `/kidney-failure/symptoms-causes/syc-20369048` |
| 24 | Gastritis | `/gastritis/symptoms-causes/syc-20355807` |
| 25 | Peptic Ulcer | `/peptic-ulcer/symptoms-causes/syc-20354223` |

### Scraping Settings (RAG.ipynb Cell-1)
```python
# User Agent for requests
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

# Fetch settings
timeout = 15 seconds
sleep = 2 seconds (between requests to avoid rate limiting)

# HTML parsing with BeautifulSoup
- Removes navigation/footer/header noise
- Extracts content by heading sections
- Filters out noise keywords (Mayo clinic branding, etc.)
- Deduplicates similar content
```

### Output Format
Each disease file is structured as JSON with sections and content:
```json
[
    {
        "section": "症状",
        "content": ["症状1", "症状2", ...]
    },
    {
        "section": "病因",
        "content": ["病因1", "病因2", ...]
    }
]
```

---

## 4. Language Models Currently Used

### Primary LLM Model (run_rag.py & RAG.ipynb)
**Model**: `Qwen/Qwen2-1.5B-Instruct`
- **Provider**: Alibaba Qwen Series
- **Size**: 1.5 Billion parameters
- **Task**: Text generation with instruction tuning
- **Configuration**:
  - Max tokens: 512
  - Device: Auto-selected (MPS on Mac, CUDA on GPU, CPU fallback)
  - Truncation: Enabled

### Embedding Model (All scripts)
**Model**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Provider**: Sentence Transformers (HuggingFace)
- **Capability**: Multilingual embeddings (supports Chinese)
- **Usage**: Encodes text for vector search
- **Configuration**:
  - Device: CUDA if available, else CPU

### Models Tested in evaluate_models.py
1. **Qwen/Qwen2-1.5B-Instruct** (Alibaba)
   - Best for Chinese instruction following
   
2. **microsoft/phi-2** (Microsoft)
   - General purpose language model
   
3. **google/gemma-2b-it** (Google)
   - Instruction-tuned Gemma variant
   
4. **TinyLlama/TinyLlama-1.1B-Chat-v1.0** (TinyLlama)
   - Lightweight chat model
   
5. **stabilityai/stablelm-2-zephyr-1_6b** (Stability AI)
   - Zephyr-based StableLM variant
   
6. **HuggingFaceTB/SmolLM2-1.7B-Instruct** (HuggingFace)
   - Small language model with instruction tuning

### Model Loading
All models are loaded from HuggingFace Hub via `transformers.pipeline()`:
```python
llm_pipe = pipeline(
    "text-generation",
    model=model_name,
    device_map="auto",
    max_length=512,
    truncation=True,
    trust_remote_code=True  # For special models
)
```

---

## 5. Language-Specific Settings

### Chinese Language Configuration

#### Input/Output Language
- **Query Language**: Simplified Chinese (simplified mandarin)
- **Response Language**: Simplified Chinese
- **Data Language**: Simplified Chinese from Mayo Clinic zh-hans portal

#### Character Encoding
- **All files**: UTF-8 encoding
- **JSON files**: `ensure_ascii=False` (preserves Chinese characters)

#### Text Processing
```python
# In load_all_json():
encoding='utf-8'

# In generate_answer():
prompt = f"请根据以下资料回答问题：\n\n{context}\n\n问题：{query}\n\n请用简体中文回答。"
# Translation: "Please answer the question based on the following information: ... Please answer in simplified Chinese."
```

#### Multilingual Embeddings
The embedding model `paraphrase-multilingual-MiniLM-L12-v2` supports:
- English
- Chinese (Simplified & Traditional)
- 50+ other languages
- Cross-lingual semantic search capability

#### Test Questions (Chinese)
1. 肺炎怎么治疗 (Pneumonia treatment)
2. 糖尿病的症状有哪些 (Diabetes symptoms)
3. 如何预防高血压 (Hypertension prevention)
4. 阿尔茨海默病的早期症状 (Alzheimer's symptoms)
5. 哮喘发作时应该怎么办 (Asthma attack response)
6. 中风的主要危险因素是什么 (Stroke risk factors)
7. 抑郁症有哪些症状 (Depression symptoms)
8. 肝硬化是如何引起的 (Cirrhosis causes)
9. 骨质疏松症如何预防 (Osteoporosis prevention)
10. 结核病的传播方式 (Tuberculosis transmission)

---

## 6. Configuration Files and Settings

### Key Configuration Constants

#### Data Paths (run_rag.py, line 11-12)
```python
DATA_DIR = "/Users/volvol/NEU/courses/DS5500 Capstone/P2/disease_data"
VECTOR_STORE_PATH = "vectorstore/faiss_index"
```

#### Vector Search Settings (run_rag.py, line 76)
```python
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}  # Retrieve top 3 documents
)
```

#### Text Chunking Settings (all scripts)
```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,      # 300 characters per chunk
    chunk_overlap=50     # 50 character overlap between chunks
)
```

#### LLM Generation Settings (evaluate_models.py)
```python
llm_pipe(
    prompt,
    max_new_tokens=256,       # Maximum response length
    do_sample=False,          # Deterministic generation
    pad_token_id=tokenizer.eos_token_id
)
```

#### Quick Evaluation Optimizations (evaluate_models_quick.py)
```python
max_new_tokens=200,          # Shorter responses
context = context[:200]      # Truncate context to 200 chars
```

### Environment Detection
```python
# Device selection (automatic)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Mac MPS (Metal Performance Shaders) is auto-selected by device_map="auto"
```

---

## 7. Data Flow

### 1. Web Scraping & Data Preparation
```
Mayo Clinic Chinese URLs
    ↓
RAG.ipynb Cell-1: Fetch & Parse HTML
    ↓
BeautifulSoup: Extract sections & content
    ↓
disease_data/: Save as JSON files (25 diseases)
```

### 2. Vector Store Creation
```
disease_data/: Load JSON files
    ↓
load_all_json(): Parse JSON structure
    ↓
RecursiveCharacterTextSplitter: Chunk to 300 chars
    ↓
HuggingFaceEmbeddings: Convert to vectors
    ↓
FAISS: Create vector index
    ↓
vectorstore/faiss_index: Persist locally
```

### 3. Query Processing (RAG Pipeline)
```
User Query (Chinese)
    ↓
Embedding Model: Convert query to vector
    ↓
FAISS Retriever: Find top 3 similar documents (k=3)
    ↓
Retrieved Context (3 documents)
    ↓
Prompt Construction: Combine context + query
    ↓
LLM Model: Generate response (512 max tokens)
    ↓
Answer (Chinese text)
```

### 4. Evaluation Pipeline
```
10 Test Queries
    ↓
For each model:
    ├── Load model from HuggingFace
    ├── For each query:
    │   ├── Retrieve documents
    │   ├── Generate answer
    │   ├── Calculate 4 metrics
    │   └── Store results
    └── Compute averages
    ↓
results.csv: Output results table
```

---

## 8. Dependencies & Libraries

### Core Libraries
| Library | Version | Purpose |
|---------|---------|---------|
| torch | latest | Tensor operations, GPU support |
| transformers | latest | HuggingFace model loading |
| langchain | latest | RAG framework |
| langchain-text-splitters | latest | Text chunking |
| langchain-community | latest | FAISS integration |
| langchain-huggingface | latest | HuggingFace embeddings |
| pandas | latest | Data processing, CSV output |
| numpy | latest | Numerical operations |
| requests | latest | HTTP requests for web scraping |
| beautifulsoup4 | latest | HTML parsing |
| tqdm | latest | Progress bars |
| tabulate | latest | Table formatting |
| faiss | latest | Vector similarity search |
| sentence-transformers | latest | Embedding models |

### Important Notes
- No `requirements.txt` file in repository
- All dependencies are assumed to be pre-installed
- Models are downloaded on-demand from HuggingFace Hub
- FAISS comes with PyTorch (torch.backends includes FAISS)

---

## 9. Output Files

### Generated Files
1. **disease_data/**: 25 JSON files (one per disease)
2. **vectorstore/faiss_index/**: FAISS vector store
   - `index.faiss`: Binary vector database
   - `index.pkl`: Metadata pickle file
3. **model_evaluation_results.csv**: Evaluation results table
   - Columns: Model, Recall@10, Answer Supported, Context Precision, Top3 Keyword Acc, Avg Score

---

## 10. Recent Updates (Nov 11, 2025)

### Test Query Expansion
- Expanded from 5 to 10 test queries
- Better disease coverage (infectious, chronic, neurological, mental health)
- More robust statistical evaluation
- Updated in all three files: `evaluate_models.py`, `evaluate_models_quick.py`, `RAG.ipynb`

---

## 11. System Requirements & Performance

### Hardware Requirements
- **Minimum RAM**: 16 GB (recommended for loading multiple models)
- **GPU**: Optional (NVIDIA with CUDA or Apple Silicon with MPS)
- **Storage**: ~10 GB for model downloads
- **Disk**: 100 MB for vector store

### Evaluation Times
- **Quick Evaluation** (3 models, 10 queries): ~15-20 minutes
- **Full Evaluation** (6 models, 10 queries): ~40-60 minutes
- **First Run**: Additional time for model downloads (~30 minutes for all models)

---

## 12. Key Observations

### Strengths
1. Multilingual RAG system specifically optimized for Chinese
2. Reliable medical data source (Mayo Clinic)
3. Comprehensive model evaluation framework
4. Persistent vector store for fast repeated queries
5. Clean separation of concerns (scraping, embedding, generation, evaluation)

### Current Status
1. Disease data files appear empty (size=2 bytes) - likely moved to Google Drive
2. Vector store is built and cached locally
3. Evaluation scripts are complete and functional
4. System supports both notebook and CLI execution

---

## 13. How to Run

### Option 1: Quick Test (3 models, 10 questions)
```bash
cd "/Users/volvol/NEU/courses/DS5500 Capstone/P2"
python3 evaluate_models_quick.py
```

### Option 2: Full Evaluation (6 models, 10 questions)
```bash
python3 evaluate_models.py
```

### Option 3: Standalone RAG System
```bash
python3 run_rag.py
```

### Option 4: Jupyter Notebook
- Open RAG.ipynb
- Run Cell-5 for RAG pipeline
- Run Cell-6 for evaluation (if implemented)

---

Generated: 2025-11-11
