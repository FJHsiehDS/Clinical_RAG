# Migration Summary: Chinese to English

## Overview
All scripts have been updated to use English content from Mayo Clinic and English-specific models instead of multilingual ones.

## Key Changes

### 1. Web Scraping (RAG.ipynb - Cell 1)
- **URLs Changed**: From `https://www.mayoclinic.org/zh-hans/` (Chinese) to `https://www.mayoclinic.org/` (English)
- **Output Folder**: Changed from `疾病数据` to `disease_data`
- **All 25 disease URLs** now point to English Mayo Clinic pages
- **Comments and messages**: All translated to English

### 2. Embedding Model
**Changed across all scripts:**
- **Old**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Multilingual)
- **New**: `sentence-transformers/all-MiniLM-L6-v2` (English-specific)

**Benefits of the new model:**
- Better performance on English text
- Smaller model size (~80MB vs ~420MB)
- Faster embedding computation
- More accurate semantic search for English queries

### 3. Test Queries
All test queries converted from Chinese to English:

| Old (Chinese) | New (English) |
|--------------|---------------|
| 肺炎怎么治疗 | How to treat pneumonia |
| 糖尿病的症状有哪些 | What are the symptoms of diabetes |
| 如何预防高血压 | How to prevent high blood pressure |
| 阿尔茨海默病的早期症状 | What are the early symptoms of Alzheimer's disease |
| 哮喘发作时应该怎么办 | What to do during an asthma attack |
| 中风的主要危险因素是什么 | What are the main risk factors for stroke |
| 抑郁症有哪些症状 | What are the symptoms of depression |
| 肝硬化是如何引起的 | What causes cirrhosis |
| 骨质疏松症如何预防 | How to prevent osteoporosis |
| 结核病的传播方式 | How does tuberculosis spread |

### 4. Expected Keywords
All expected keywords converted to English:

| Old (Chinese) | New (English) |
|--------------|---------------|
| 抗生素, 治疗, 药物 | antibiotics, treatment, medication |
| 症状, 血糖, 口渴 | symptoms, blood sugar, thirst |
| 预防, 血压, 饮食 | prevent, blood pressure, diet |
| 记忆, 症状, 认知 | memory, symptoms, cognitive |
| (and so on...) | (all keywords translated) |

### 5. Prompts
All LLM prompts updated to English:

**Old Chinese Prompt:**
```
请根据以下资料简短回答问题：

{context}

问题：{query}

请用简体中文简洁回答。
```

**New English Prompt:**
```
Based on the following information, provide a brief answer to the question:

{context}

Question: {query}

Please provide a concise answer in English.
```

### 6. Comments and Output Messages
All code comments and print messages translated to English:

- Configuration sections: `配置` → `Configuration`
- Data loading: `数据加载` → `Data Loading`
- Text splitting: `文本切分` → `Text Splitting`
- Build vector store: `构建向量库` → `Build Vector Store`
- Main pipeline: `主流程` → `Main Pipeline`
- Status messages: All Chinese messages → English equivalents

### 7. Data Field Labels
- `文件:` → `File:`
- `章节:` → `Section:`
- `内容:` → `Content:`
- `未知章节` → `Unknown Section`

## Files Updated

1. **RAG.ipynb**
   - Web scraping cell updated with English URLs
   - RAG pipeline cell updated with English model and prompts
   - All comments and markdown cells in English

2. **run_rag.py**
   - Embedding model changed to English-specific
   - Test queries in English
   - All prompts and comments in English
   - Output messages in English

3. **evaluate_models.py**
   - Embedding model changed to English-specific
   - 10 test queries with English keywords
   - All evaluation metrics documented in English
   - All comments and output messages in English

4. **evaluate_models_quick.py**
   - Same changes as evaluate_models.py
   - Uses 3 models instead of 6 for faster testing

## Next Steps

### 1. Scrape New English Data
Run the first cell of RAG.ipynb to scrape English content from Mayo Clinic:
```python
# This will create disease_data/ folder with 25 JSON files
python -c "from RAG import main; main()"
```

Or run the notebook cell directly in Jupyter.

### 2. Delete Old Vector Store
The old vector store was built with Chinese data and multilingual embeddings:
```bash
rm -rf vectorstore/faiss_index
```

### 3. Rebuild Vector Store
Run any of the scripts to automatically rebuild the vector store with English data:
```bash
python run_rag.py
# or
python evaluate_models_quick.py
# or
python evaluate_models.py
```

### 4. Test the System
The scripts will automatically test with English queries:
- "How to treat pneumonia"
- "What are the symptoms of diabetes"
- "How to prevent high blood pressure"

### 5. Verify Results
Check that:
- Responses are in English
- Relevant documents are retrieved correctly
- Evaluation metrics make sense with English keywords

## Expected Improvements

1. **Better Retrieval**: English-specific embeddings should provide more accurate semantic search
2. **Better Keyword Matching**: English keywords will match the scraped English content
3. **More Natural Responses**: Models will generate responses based on English context
4. **Consistent Language**: No mixing of Chinese and English in responses

## Model Compatibility

All LLM models remain the same and will work with English:
- Qwen/Qwen2-1.5B-Instruct
- microsoft/phi-2
- google/gemma-2b-it
- TinyLlama/TinyLlama-1.1B-Chat-v1.0
- stabilityai/stablelm-2-zephyr-1_6b
- HuggingFaceTB/SmolLM2-1.7B-Instruct

These models are all capable of understanding and generating English text, and many perform better on English than on Chinese.

## Troubleshooting

### If you see Chinese responses:
- Make sure you deleted the old vector store
- Verify you're running the updated scripts
- Check that disease_data/ contains English JSON files

### If embeddings fail:
- The new model will be downloaded automatically (~80MB)
- Ensure internet connection for first run
- Check ~/.cache/huggingface/ for cached models

### If scraping fails:
- Check internet connection
- Mayo Clinic might be blocking requests - add delays between requests
- Verify URLs are still valid
