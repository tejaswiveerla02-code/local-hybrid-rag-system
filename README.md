# Local Hybrid RAG System

A local Retrieval-Augmented Generation (RAG) system that answers questions from PDF documents using hybrid information retrieval, cross-encoder reranking, evidence selection, and language model-based answer generation.

## Project Overview

Traditional language models can generate answers without referring to a specific document. This project implements a local RAG pipeline that retrieves relevant information from a PDF document and uses that evidence to generate answers.

## Architecture

```text
PDF Document
     |
Text Extraction
     |
Text Chunking
     |
     +------------------+
     |                  |
 Dense Retrieval    Sparse Retrieval
    (FAISS)            (BM25)
     |                  |
     +--------+---------+
              |
       Hybrid Retrieval
              |
       Cross-Encoder
         Reranking
              |
       Evidence Selection
              |
       FLAN-T5 Generation
              |
        Final Answer
```

## Features

- PDF loading and text extraction
- Text chunking
- Dense retrieval using FAISS
- Sparse retrieval using BM25
- Hybrid retrieval and Reciprocal Rank Fusion
- Cross-encoder reranking
- Evidence selection from retrieved passages
- Local answer generation using FLAN-T5

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| PDF processing | PyPDFLoader |
| Text splitting | RecursiveCharacterTextSplitter |
| Dense retrieval | FAISS |
| Embeddings | Sentence Transformers |
| Sparse retrieval | BM25 |
| Reranking | CrossEncoder |
| Answer generation | FLAN-T5 |
| Framework | LangChain and Hugging Face Transformers |

## Project Structure

```text
local-hybrid-rag-system/
│
├── data/
│   └── sample.pdf
│
├── src/
│   └── rag.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

Place your own PDF document inside the `data` folder and name it `sample.pdf`.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/tejaswiveerla02-code/local-hybrid-rag-system.git
cd local-hybrid-rag-system
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Add your PDF

Place your PDF document at:

```text
data/sample.pdf
```

### 6. Run the application

```bash
python src/rag.py
```

## Current Status

The system successfully performs PDF ingestion, hybrid retrieval, candidate reranking, evidence selection, and answer generation.

Initial experiments demonstrate successful retrieval of relevant passages from research documents.

Answer completeness and consistency still require improvement, particularly for questions requiring synthesis across multiple passages.

## Future Improvements

- Improve evidence selection and contextual relevance.
- Evaluate stronger local language models.
- Improve answer faithfulness and completeness.
- Introduce quantitative retrieval evaluation metrics.
- Test on multiple research documents.
- Develop a systematic RAG evaluation framework.

## Author

Tejaswi Veerla

GitHub: https://github.com/tejaswiveerla02-code
