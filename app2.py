import streamlit as st
import google.generativeai as genai
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path
from pypdf import PdfReader
import os



# CONFIG

GOOGLE_API_KEY = "AIzaSyCuWdrba8ReXkaBQOsXVjbDRguGOSYyH10"
MODEL_NAME = "gemini-2.5-flash"
DATA_PATH = "resume.txt"   # OR resume.pdf


# Initialize Gemini

genai.configure(api_key=GOOGLE_API_KEY)
llm = genai.GenerativeModel(MODEL_NAME)

# Embedding Model

embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Load & Chunk Documents

def load_documents(path, chunk_size=500):
    path = Path(path)
    text = ""

    if path.suffix == ".txt":
        text = path.read_text(encoding="utf-8", errors="ignore")

    elif path.suffix == ".pdf":
        reader = PdfReader(path)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

    else:
        raise ValueError("Unsupported file format")

    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

docs = load_documents(DATA_PATH)


# FAISS Index

doc_embeddings = embedder.encode(docs)
dimension = doc_embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(np.array(doc_embeddings))


# Retriever

def retrieve(query, k=3):
    q_emb = embedder.encode([query])
    _, indices = index.search(np.array(q_emb), k)
    return [docs[i] for i in indices[0]]


# RAG Prompt

def rag_prompt(query, context):
    return f"""
You are a resume analysis assistant.
Answer ONLY using the context below.
If the answer is not present, say you cannot find it.

Context:
{context}

Question:
{query}
"""


# STREAMLIT UI

st.set_page_config(page_title="Resume RAG with Gemini")
st.title("📄 Resume Reader (Gemini RAG)")

query = st.chat_input("Ask a question about the resume...")

if query:
    with st.spinner("Analyzing resume..."):
        retrieved_docs = retrieve(query)
        context = "\n\n".join(retrieved_docs)
        prompt = rag_prompt(query, context)
        response = llm.generate_content(prompt)

    st.chat_message("user").markdown(query)
    st.chat_message("assistant").markdown(response.text)
