# ✦ Jobin's AI

*A modern Retrieval-Augmented Generation (RAG) application for conversational AI and document intelligence.*

---

## Overview

Jobin's AI is a production-inspired conversational AI application that combines Large Language Models (LLMs), semantic search, and Retrieval-Augmented Generation (RAG) to provide accurate, context-aware responses from both general knowledge and user-provided PDF documents.

The application dynamically switches between a standard conversational assistant and a document-aware assistant depending on whether supporting documents have been uploaded. By combining conversational memory with vector similarity search, the system maintains context across interactions while grounding responses in retrieved document content whenever available.

The project demonstrates an end-to-end Generative AI workflow including document ingestion, embedding generation, vector indexing, conversational retrieval, and context-aware response generation.

---

## Key Features

* Multi-turn conversational AI with persistent chat history
* Retrieval-Augmented Generation (RAG) for PDF-based question answering
* Semantic document search using vector embeddings
* Automatic query contextualization for follow-up questions
* History-aware retrieval to improve conversational continuity
* Intelligent switching between General Chat and Document Intelligence modes
* Multiple PDF support with automatic document ingestion
* High-performance inference powered by OpenAI GPT-OSS 120B via Groq
* Modern Streamlit interface with responsive user experience
* Modular architecture designed for future expansion

---

## Solution Architecture

```text
                    ┌─────────────────────────┐
                    │      Streamlit UI       │
                    └────────────┬────────────┘
                                 │
                    User Question / PDF Upload
                                 │
             ┌───────────────────┴───────────────────┐
             │                                       │
      General Conversation                    PDF Uploaded
             │                                       │
             ▼                                       ▼
      Prompt Template                       PDF Processing
             │                                       │
             │                           Recursive Text Splitter
             │                                       │
             │                              Embedding Generation
             │                                       │
             │                                 Chroma Vector DB
             │                                       │
             │                          History Aware Retriever
             │                                       │
             └──────────────► Prompt Assembly ◄──────┘
                                 │
                          OpenAI GPT-OSS 120B
                              (via Groq)
                                 │
                           Final AI Response
```

---

## Technical Workflow

### 1. Document Ingestion

Uploaded PDF documents are parsed using LangChain document loaders. The extracted text is normalized before downstream processing.

### 2. Text Chunking

Documents are segmented using a Recursive Character Text Splitter to preserve contextual relationships while ensuring compatibility with embedding models.

### 3. Embedding Generation

Each document chunk is converted into dense vector representations using Sentence Transformers, enabling semantic similarity search.

### 4. Vector Indexing

Generated embeddings are stored in ChromaDB, allowing efficient retrieval of semantically relevant content.

### 5. History-Aware Retrieval

User questions are rewritten into standalone queries whenever conversational context is required, improving retrieval quality during follow-up interactions.

### 6. Context Construction

Relevant document chunks are retrieved and injected into the prompt alongside conversation history.

### 7. Response Generation

OpenAI GPT-OSS 120B generates grounded, context-aware responses while maintaining conversational continuity.

---

# Technology Stack

## Programming

* Python 3.11+

## LLM

* OpenAI GPT-OSS 120B (Groq)

## AI Framework

* LangChain

## Vector Database

* ChromaDB

## Embeddings

* HuggingFace Sentence Transformers
* all-MiniLM-L6-v2

## Document Processing

* PyPDFLoader
* RecursiveCharacterTextSplitter

## Conversational Memory

* RunnableWithMessageHistory
* ChatMessageHistory

## Frontend

* Streamlit
* HTML
* CSS

---

# Project Structure

```text
Jobins-AI/
│
├── app.py
├── requirements.txt
├── README.md
├── .env
│
├── assets/
│
├── uploaded_documents/
│
└── screenshots/
```

---

# Installation

Clone the repository

```bash
git clone https://github.com/yourusername/jobins-ai.git

cd jobins-ai
```

Create a virtual environment

```bash
python -m venv venv
```

Activate the environment

Windows

```bash
venv\Scripts\activate
```

macOS/Linux

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Environment Variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_api_key_here
```

---

# Running the Application

```bash
streamlit run app.py
```

---

# Supported Workflow

### General AI Conversation

```
User Question
      │
      ▼
Prompt Template
      │
      ▼
OpenAI GPT-OSS 120B
      │
      ▼
AI Response
```

---

### Document Intelligence

```
Upload PDF
      │
      ▼
Text Extraction
      │
      ▼
Chunking
      │
      ▼
Embeddings
      │
      ▼
Vector Store
      │
      ▼
Semantic Retrieval
      │
      ▼
Prompt Construction
      │
      ▼
OpenAI GPT-OSS 120B
      │
      ▼
Grounded Response
```

---

# Current Capabilities

* Conversational AI
* Retrieval-Augmented Generation
* Semantic Search
* Multi-document Question Answering
* Conversational Memory
* Context-Aware Retrieval
* PDF Knowledge Extraction
* Follow-up Question Understanding

---

# Future Enhancements

* Streaming token-by-token responses
* Source citations with page references
* Multi-session chat history
* Persistent vector database
* Authentication and user profiles
* Conversation export
* Speech-to-text input
* Image and DOCX support
* Docker deployment
* FastAPI backend
* React / Next.js frontend
* Kubernetes deployment
* CI/CD integration
* Observability with LangSmith
* Cloud deployment on AWS

---

# Why Retrieval-Augmented Generation?

Traditional LLMs are limited by their training data and knowledge cutoff. Retrieval-Augmented Generation improves response quality by retrieving relevant information from external documents before generating an answer.

Benefits include:

* Reduced hallucinations
* Improved factual grounding
* Better handling of domain-specific documents
* Support for private knowledge bases
* No model retraining required

---

# Skills Demonstrated

* Large Language Models (LLMs)
* Retrieval-Augmented Generation (RAG)
* Semantic Search
* Vector Databases
* Prompt Engineering
* Embedding Models
* Conversational AI
* Context Management
* LangChain
* ChromaDB
* Streamlit Application Development
* Document Intelligence
* Python Software Development

---

# Performance Considerations

The application is designed with modular components that allow independent scaling of document ingestion, embedding generation, retrieval, and inference. This architecture enables straightforward migration to production environments by replacing local vector storage with managed vector databases and deploying the inference pipeline behind scalable APIs.

---

# License

This project is intended for educational, research, and portfolio purposes.

---

# Author

**Jobin Samuel**

AI / Machine Learning Engineer

Specializations:

* Generative AI
* Retrieval-Augmented Generation (RAG)
* Machine Learning
* Deep Learning
* Natural Language Processing
* MLOps
* Cloud AI Solutions
