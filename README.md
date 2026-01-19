# Local LLM RAG System (Intel macOS)

An end-to-end **Retrieval-Augmented Generation (RAG)** application that runs **locally on an Intel Mac**, allowing users to upload documents and ask natural language questions grounded strictly in the uploaded content.

This project focuses on understanding **LLM system design, retrieval pipelines, and local inference tradeoffs**, rather than relying on cloud APIs.

---

## 🚀 Features

- Upload documents (PDF / TXT / MD)
- Automatic document chunking and embedding
- Local vector database using ChromaDB
- Context-aware question answering (RAG)
- Fully offline execution
- Transparent retrieval (view source chunks)
- Interactive web UI using Streamlit

---

## 🧠 Architecture Overview

- User Query
- Vector Retrieval (ChromaDB)
- Relevant Document Chunks
- Local LLM (Ollama)
- Final Answer (Grounded in Documents)

---

## 🛠️ Tech Stack

### Frontend
- **Streamlit** – interactive web interface

### Backend / AI
- **LangChain** – document loading, chunking, retrieval
- **ChromaDB** – local vector database
- **Ollama** – local LLM inference and embeddings

### Models
- **Chat model:** `phi3:mini`
- **Embedding model:** `nomic-embed-text`

---

## 💻 System Requirements

- macOS (Intel)
- Python 3.9+
- Minimum 8 GB RAM (16 GB recommended)
- Ollama installed locally

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the repository
```bash
git clone <your-repo-url>
cd llm-rag-project
```
2️⃣ Create and activate virtual environment
```
python3 -m venv .venv
source .venv/bin/activate
```
3️⃣ Install dependencies
```
pip install -r requirements.txt
```
4️⃣ Install and start Ollama
```
brew install ollama
brew services start ollama
```

5️⃣ Pull required models
```
ollama pull phi3:mini
ollama pull nomic-embed-text
```

Verify:
```
ollama list
```
▶️ Run the Application
```
streamlit run app.py
```
