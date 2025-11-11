# RAG Model Evaluation System

## Overview
This evaluation system compares the performance of 6 popular lightweight language models on a medical RAG (Retrieval-Augmented Generation) system using disease information from Mayo Clinic.

## Models Evaluated
1. **Qwen/Qwen2-1.5B-Instruct** - Alibaba's Qwen series
2. **microsoft/phi-2** - Microsoft's Phi-2 model
3. **google/gemma-2b-it** - Google's Gemma instruction-tuned model
4. **TinyLlama/TinyLlama-1.1B-Chat-v1.0** - TinyLlama chat model
5. **stabilityai/stablelm-2-zephyr-1_6b** - Stability AI's StableLM
6. **HuggingFaceTB/SmolLM2-1.7B-Instruct** - HuggingFace's SmolLM2

## Evaluation Metrics

### 1. Recall@10
**Definition**: Percentage of relevant documents found in the top 10 retrieved documents.

**Formula**: `relevant_found / total_relevant`

**Range**: 0.0 to 1.0 (higher is better)

**Purpose**: Measures how well the retrieval system finds relevant documents for the query.

### 2. Answer Supported
**Definition**: Proportion of the answer that is supported by the retrieved context.

**Formula**: `supported_phrases / total_phrases`

**Range**: 0.0 to 1.0 (higher is better)

**Purpose**: Measures how faithful the model's answer is to the provided context (reduces hallucinations).

### 3. Context Precision
**Definition**: Proportion of retrieved documents that are actually relevant to the query.

**Formula**: `relevant_retrieved / total_retrieved`

**Range**: 0.0 to 1.0 (higher is better)

**Purpose**: Measures the quality of retrieved documents (precision of retrieval).

### 4. Top3 Keyword Accuracy
**Definition**: Accuracy of including expected keywords in the answer (only checks top 3 keywords).

**Formula**: `matched_keywords / 3`

**Range**: 0.0 to 1.0 (higher is better)

**Purpose**: Measures if the model's answer contains the most important expected keywords.

### 5. Average Score
**Definition**: Mean of all four metrics above.

**Purpose**: Overall model performance ranking.

## Test Queries

The evaluation uses 10 test queries covering different diseases:

1. **肺炎怎么治疗** (How to treat pneumonia)
   - Expected keywords: 抗生素, 治疗, 药物
   - Relevant doc: Pneumonia.json

2. **糖尿病的症状有哪些** (What are the symptoms of diabetes)
   - Expected keywords: 症状, 血糖, 口渴
   - Relevant doc: Diabetes.json

3. **如何预防高血压** (How to prevent hypertension)
   - Expected keywords: 预防, 血压, 饮食
   - Relevant doc: Hypertension.json

4. **阿尔茨海默病的早期症状** (Early symptoms of Alzheimer's disease)
   - Expected keywords: 记忆, 症状, 认知
   - Relevant doc: Alzheimer's Disease.json

5. **哮喘发作时应该怎么办** (What to do during asthma attack)
   - Expected keywords: 哮喘, 治疗, 药物
   - Relevant doc: Asthma.json

6. **中风的主要危险因素是什么** (What are the main risk factors for stroke)
   - Expected keywords: 中风, 危险, 因素
   - Relevant doc: Stroke.json

7. **抑郁症有哪些症状** (What are the symptoms of depression)
   - Expected keywords: 抑郁, 症状, 情绪
   - Relevant doc: Depression.json

8. **肝硬化是如何引起的** (How is cirrhosis caused)
   - Expected keywords: 肝硬化, 原因, 肝脏
   - Relevant doc: Cirrhosis.json

9. **骨质疏松症如何预防** (How to prevent osteoporosis)
   - Expected keywords: 骨质疏松, 预防, 钙
   - Relevant doc: Osteoporosis.json

10. **结核病的传播方式** (How tuberculosis is transmitted)
    - Expected keywords: 结核, 传播, 空气
    - Relevant doc: Tuberculosis.json

## How to Run

### Option 1: Run standalone Python script
```bash
cd "/Users/volvol/NEU/courses/DS5500 Capstone/P2"
python3 evaluate_models.py
```

### Option 2: Run quick test (3 models only)
```bash
python3 evaluate_models_quick.py
```

### Option 3: Run in Jupyter Notebook
Open `RAG.ipynb` and run the evaluation cell after running the main RAG cell.

## Output

The evaluation generates:
1. **Console output**: Progress updates and final results table
2. **CSV file**: `model_evaluation_results.csv` with detailed metrics

### Example Output Format
```
+----------------------------+-------------+-------------------+--------------------+---------------------+-------------+
| Model                      | Recall@10   | Answer Supported  | Context Precision  | Top3 Keyword Acc    | Avg Score   |
+============================+=============+===================+====================+=====================+=============+
| Qwen2-1.5B-Instruct        | 0.8500      | 0.7234            | 0.6667             | 0.8000              | 0.7600      |
| SmolLM2-1.7B-Instruct      | 0.8000      | 0.6891            | 0.6333             | 0.7333              | 0.7139      |
| phi-2                      | 0.7500      | 0.6543            | 0.6000             | 0.7000              | 0.6761      |
| ...                        | ...         | ...               | ...                | ...                 | ...         |
+----------------------------+-------------+-------------------+--------------------+---------------------+-------------+
```

## Files Created

1. **evaluate_models.py** - Full evaluation script (6 models)
2. **evaluate_models_quick.py** - Quick test script (3 models)
3. **model_evaluation_results.csv** - Results in CSV format
4. **EVALUATION_README.md** - This documentation

## Notes

- Evaluation takes significant time (~30-60 minutes for all 6 models)
- First run will download models from HuggingFace (~10GB total)
- Models are automatically loaded on MPS (Mac) or CUDA (GPU) when available
- Failed model evaluations are marked with 0.0 scores

## Interpretation

**Good performance indicators:**
- Recall@10 > 0.7 (finding relevant documents)
- Answer Supported > 0.6 (staying faithful to context)
- Context Precision > 0.5 (retrieving relevant documents)
- Top3 Keyword Acc > 0.6 (including key information)
- Average Score > 0.65 (overall good performance)

**Best model selection:**
The model with the highest Average Score is recommended for production use.
