# RAG Medical Q&A System - Documentation Index

This directory now contains comprehensive documentation for the codebase. Here's what you'll find:

## Documentation Files (3 new files created)

### 1. CODEBASE_OVERVIEW.md (16 KB) - COMPREHENSIVE GUIDE
**Best for**: Understanding the entire system architecture and design

**Contents**:
- Project summary and type
- Complete project structure
- Detailed script descriptions (4 scripts)
- Web scraping configuration (25 diseases, Mayo Clinic URLs)
- Language models used (Qwen2-1.5B, embedding model, 6 test models)
- Language-specific settings (Chinese optimization)
- Configuration files and settings
- Data flow diagrams (4 pipelines)
- Dependencies and libraries
- Output files
- Recent updates
- System requirements
- Key observations
- How to run instructions

**Use when**: You need complete understanding of the system

---

### 2. QUICK_REFERENCE.md (5.4 KB) - QUICK LOOKUP GUIDE
**Best for**: Finding information quickly without reading everything

**Contents**:
- Key files at a glance (table format)
- Core models (LLM, embeddings, test models)
- Data pipeline diagram
- Configuration quick reference
- Web scraping URLs
- Test queries (10 Chinese questions with English translations)
- How to run (4 options with commands)
- Language support
- Dependencies
- Recent changes
- System requirements
- File sizes
- Key code locations with snippets

**Use when**: You need specific information quickly

---

### 3. CODE_SNIPPETS.md (15 KB) - CODE REFERENCE
**Best for**: Copy-paste code and understanding implementation details

**Contents**:
- 20 key code snippets with line references
- Function implementations
- Configuration code
- Data loading and processing
- Model initialization and loading
- RAG pipeline code
- Web scraping setup
- HTML parsing with BeautifulSoup
- Evaluation metrics implementations
- Model evaluation loop
- Results output and saving
- Device detection
- Configuration constants
- Test query structure
- Command reference

**Use when**: You're working with the code or need implementation details

---

## Existing Documentation Files

### UPDATE_SUMMARY.md
- Changes made on Nov 11, 2025
- Test query expansion (5 to 10 questions)
- Files updated
- Impact on evaluation
- How to run updated evaluation

### EVALUATION_README.md
- Evaluation system overview
- 6 models evaluated
- 5 evaluation metrics explained
- 10 test queries
- How to run evaluation
- Output format
- Performance interpretation

---

## File Access Quick Links

```
Project Root: /Users/volvol/NEU/courses/DS5500 Capstone/P2/

Documentation:
├── CODEBASE_OVERVIEW.md (start here for complete understanding)
├── QUICK_REFERENCE.md (for quick lookups)
├── CODE_SNIPPETS.md (for code implementation)
├── README_DOCUMENTATION.md (this file)
├── EVALUATION_README.md (evaluation details)
└── UPDATE_SUMMARY.md (recent changes)

Source Code:
├── RAG.ipynb (main notebook)
├── run_rag.py (standalone RAG)
├── evaluate_models.py (full evaluation: 6 models)
└── evaluate_models_quick.py (quick evaluation: 3 models)

Data:
├── disease_data/ (25 disease JSON files - empty)
├── vectorstore/faiss_index/ (FAISS vector store - cached)
└── model_evaluation_results.csv (evaluation output)
```

---

## Reading Guide by Use Case

### I want to understand the whole project
1. Start with **QUICK_REFERENCE.md** (5 minutes)
2. Then read **CODEBASE_OVERVIEW.md** (30 minutes)
3. Check specific sections in **CODE_SNIPPETS.md** as needed

### I need to run the system
1. Check **QUICK_REFERENCE.md** execution section
2. Run the appropriate script (evaluate_models_quick.py or run_rag.py)
3. Refer to **CODE_SNIPPETS.md** if you need to understand the code

### I need to modify the code
1. Start with **CODE_SNIPPETS.md** for relevant sections
2. Check **CODEBASE_OVERVIEW.md** for configuration options
3. Look at actual source files for full context

### I need to add a new model
1. Review **QUICK_REFERENCE.md** model section
2. Check **CODEBASE_OVERVIEW.md** section 4 (Language Models)
3. Look at **CODE_SNIPPETS.md** section 19 (MODELS_TO_TEST configuration)
4. Edit evaluate_models.py or evaluate_models_quick.py

### I need to add a new test query
1. Check **QUICK_REFERENCE.md** test queries section
2. Review **CODE_SNIPPETS.md** section 20 (test query structure)
3. Look at section in CODEBASE_OVERVIEW.md about test queries
4. Edit evaluate_models.py or evaluate_models_quick.py

### I need to change language settings
1. Review **CODEBASE_OVERVIEW.md** section 5 (Language-Specific Settings)
2. Check **CODE_SNIPPETS.md** snippet 2 and 7 for embedding and generation
3. Look at actual configuration in source files

---

## Key Statistics

| Aspect | Value |
|--------|-------|
| Documentation Files Created | 3 new files |
| Total Documentation Size | 36.4 KB |
| Source Code Files | 4 (3 Python + 1 Notebook) |
| Total Source Code Size | 127 KB |
| Diseases in Database | 25 |
| Supported Languages | Chinese + 50+ (via embeddings) |
| Models Tested | 6 |
| Evaluation Queries | 10 |
| Evaluation Metrics | 5 |

---

## Quick Answer Lookup

### Where is the primary LLM model defined?
- **run_rag.py** line 14: LLM_MODEL_NAME
- **CODEBASE_OVERVIEW.md** section 4
- **QUICK_REFERENCE.md** Models section

### Where are web scraping URLs?
- **RAG.ipynb** Cell-1: disease_pages list
- **CODEBASE_OVERVIEW.md** section 3 (25-disease table)
- **QUICK_REFERENCE.md** Web Scraping URLs section

### Where is the vector store configuration?
- **run_rag.py** line 12: VECTOR_STORE_PATH
- **run_rag.py** lines 32-34: chunk size/overlap
- **run_rag.py** line 76: retriever configuration
- **CODE_SNIPPETS.md** snippets 3, 4, 5

### How do I change the embedding model?
- **run_rag.py** line 13: EMBEDDING_MODEL_NAME
- **All evaluation scripts** line 18: EMBEDDING_MODEL_NAME
- **CODEBASE_OVERVIEW.md** section 4 (Embedding Model)

### Where is the prompt template?
- **run_rag.py** line 52: generate_answer() function
- **CODE_SNIPPETS.md** snippet 7
- **QUICK_REFERENCE.md** Language Support section

### How do I add a new disease?
1. Add URL to disease_pages in **RAG.ipynb** Cell-1
2. Re-run scraping to generate JSON file
3. System will automatically include it in vector store

### How do I change evaluation metrics?
- All metric calculations in **evaluate_models.py** lines 114-174
- **CODE_SNIPPETS.md** snippets 11-14
- **CODEBASE_OVERVIEW.md** section 5 (Evaluation Metrics)

---

## File Statistics

```
CODEBASE_OVERVIEW.md    16 KB   13 sections, 30+ code blocks
QUICK_REFERENCE.md      5.4 KB  20 sections, tables, snippets
CODE_SNIPPETS.md        15 KB   20 code snippets with references
README_DOCUMENTATION.md 6.5 KB  Navigation and lookup guide
EVALUATION_README.md    5.9 KB  Existing evaluation documentation
UPDATE_SUMMARY.md       4.5 KB  Recent changes log

Total: 52.8 KB of documentation
```

---

## Getting Started Checklist

- [ ] Read QUICK_REFERENCE.md (5 minutes)
- [ ] Understand project structure (CODEBASE_OVERVIEW.md section 1)
- [ ] Review models used (CODEBASE_OVERVIEW.md section 4)
- [ ] Check web scraping sources (CODEBASE_OVERVIEW.md section 3)
- [ ] Review test queries (QUICK_REFERENCE.md or CODE_SNIPPETS.md)
- [ ] Run quick evaluation: `python3 evaluate_models_quick.py`
- [ ] Check results: `cat model_evaluation_results.csv`
- [ ] Read full CODEBASE_OVERVIEW.md for complete understanding

---

## Support Information

### Found a bug or issue?
Check **UPDATE_SUMMARY.md** for recent changes that might have fixed it.

### Want to understand a specific metric?
Go to **CODE_SNIPPETS.md** snippets 11-14 for metric implementations.

### Need to customize the system?
1. Read relevant section in CODEBASE_OVERVIEW.md
2. Find code snippet in CODE_SNIPPETS.md
3. Modify the source code (RAG.ipynb, run_rag.py, or evaluate_*.py)

### Performance too slow?
Check **QUICK_REFERENCE.md** System Requirements section
Consider running `evaluate_models_quick.py` instead of `evaluate_models.py`

---

## Revision History

**Created**: November 11, 2025

**Documentation Suite**:
- CODEBASE_OVERVIEW.md - New comprehensive guide
- QUICK_REFERENCE.md - New quick lookup guide  
- CODE_SNIPPETS.md - New code reference
- README_DOCUMENTATION.md - New navigation guide (this file)

**Existing**:
- UPDATE_SUMMARY.md - Updated Nov 11 (test query expansion)
- EVALUATION_README.md - Evaluation documentation

---

## Contact & Questions

For questions about:
- **System architecture**: See CODEBASE_OVERVIEW.md
- **Specific configuration**: See QUICK_REFERENCE.md
- **Code implementation**: See CODE_SNIPPETS.md
- **Running the system**: See QUICK_REFERENCE.md How to Run section
- **Model evaluation**: See EVALUATION_README.md

---

**Generated**: 2025-11-11
**Total Documentation Files**: 4 (3 new + 1 index)
**Total Documentation Size**: 52.8 KB
