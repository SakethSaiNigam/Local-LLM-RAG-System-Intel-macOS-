# Generated from: app.ipynb
# Converted at: 2026-01-19T09:51:47.489Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

# Embeddings (choose one):
# - Ollama embeddings: local
from langchain_community.embeddings import OllamaEmbeddings

# LLM: local Ollama chat model
from langchain_community.chat_models import ChatOllama

load_dotenv()

st.set_page_config(page_title="Local LLM RAG (Mac)", layout="wide")

st.title("🧠 Local LLM RAG Chat (Mac)")
st.caption("Upload documents → build a local knowledge base → chat with sources (runs on your Mac).")

# Sidebar settings
with st.sidebar:
    st.header("Settings")
    ollama_model = st.text_input("Ollama chat model", value="llama3.1:8b")
    embedding_model = st.text_input("Ollama embedding model", value="nomic-embed-text")
    persist_dir = st.text_input("Vector DB folder", value="./chroma_db")

    chunk_size = st.slider("Chunk size", 300, 2000, 900, 50)
    chunk_overlap = st.slider("Chunk overlap", 0, 500, 150, 10)

    st.divider()
    st.write("First time? Pull an embedding model:")
    st.code("ollama pull nomic-embed-text")

# Init session state
if "vectordb" not in st.session_state:
    st.session_state.vectordb = None
if "docs_loaded" not in st.session_state:
    st.session_state.docs_loaded = False

# Upload files
uploaded = st.file_uploader(
    "Upload PDF / TXT / MD files",
    type=["pdf", "txt", "md"],
    accept_multiple_files=True
)

col1, col2 = st.columns([1, 1])

def load_documents(files):
    all_docs = []
    for f in files:
        suffix = os.path.splitext(f.name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(f.read())
            tmp_path = tmp.name

        if suffix == ".pdf":
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
        else:
            loader = TextLoader(tmp_path, encoding="utf-8")
            docs = loader.load()

        all_docs.extend(docs)

        try:
            os.remove(tmp_path)
        except:
            pass
    return all_docs

def build_vector_db(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model=embedding_model)

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )
    return vectordb

with col1:
    if st.button("📥 Build / Rebuild Knowledge Base", type="primary", use_container_width=True):
        if not uploaded:
            st.warning("Upload at least one file first.")
        else:
            with st.spinner("Loading and indexing documents..."):
                docs = load_documents(uploaded)
                st.session_state.vectordb = build_vector_db(docs)
                st.session_state.docs_loaded = True
            st.success("Knowledge base ready!")

with col2:
    if st.button("🧹 Clear Knowledge Base", use_container_width=True):
        st.session_state.vectordb = None
        st.session_state.docs_loaded = False
        st.info("Cleared in-memory DB. (If you want to delete disk DB, remove the chroma folder.)")

st.divider()

# Chat
query = st.text_input("Ask a question about your uploaded documents:")

def answer_question(question):
    vectordb = st.session_state.vectordb
    retriever = vectordb.as_retriever(search_kwargs={"k": 5})

    docs = retriever.get_relevant_documents(question)

    context = "\n\n".join(
        [f"[Source {i+1}] {d.page_content}" for i, d in enumerate(docs)]
    )

    llm = ChatOllama(model=ollama_model, temperature=0.2)

    prompt = f"""
You are a helpful assistant. Answer ONLY using the context below.
If the context is insufficient, say so clearly.

CONTEXT:
{context}

QUESTION:
{question}

Return:
1) Answer
2) Bullet list of cited sources (Source 1, Source 2, ...)
"""

    resp = llm.invoke(prompt)
    return resp.content, docs

if st.button("💬 Answer", use_container_width=True):
    if not st.session_state.docs_loaded:
        st.warning("Build the knowledge base first (upload docs, then click Build).")
    elif not query.strip():
        st.warning("Type a question first.")
    else:
        with st.spinner("Thinking..."):
            answer, docs = answer_question(query)

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Sources (raw chunks)")
        for i, d in enumerate(docs, start=1):
            meta = d.metadata or {}
            st.markdown(f"**Source {i}** — {meta}")
            st.write(d.page_content[:1200] + ("..." if len(d.page_content) > 1200 else ""))
            st.divider()