import streamlit as st
import google.generativeai as genai
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path
from pypdf import PdfReader


# CONFIG

GOOGLE_API_KEY = "AIzaSyCuWdrba8ReXkaBQOsXVjbDRguGOSYyH10"
MODEL_NAME = "gemini-2.5-flash"
DATA_PATH = "resume.pdf"

# Initialize Gemini

genai.configure(api_key=GOOGLE_API_KEY)
llm = genai.GenerativeModel(MODEL_NAME)


# Load Embedding Model

embedder = SentenceTransformer("all-MiniLM-L6-v2")


# Load & Chunk Documents

def load_documents(file_path, chunk_size=500):
    path = Path(file_path)
    text = ""

    if path.suffix.lower() == ".txt":
        text = path.read_text(encoding="utf-8", errors="ignore")

    elif path.suffix.lower() == ".pdf":
        reader = PdfReader(path)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

    else:
        raise ValueError("Only TXT and PDF files are supported")

    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


# Create FAISS Index

def create_faiss_index(docs):
    embeddings = embedder.encode(docs)
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))

    return index


# Retriever

def retrieve(query, docs, index, k=3):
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
st.write("Upload a resume (PDF or TXT) and ask questions about it.")

uploaded_file = st.file_uploader(
    "Upload Resume",
    type=["pdf", "txt"]
)

if uploaded_file:
    # Save file temporarily
    file_path = Path(uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Load resume
    docs = load_documents(file_path)
    index = create_faiss_index(docs)

    st.success("Resume loaded successfully!")

    query = st.chat_input("Ask a question about the resume...")

    if query:
        with st.spinner("Analyzing resume..."):
            retrieved_docs = retrieve(query, docs, index)
            context = "\n\n".join(retrieved_docs)
            prompt = rag_prompt(query, context)
            response = llm.generate_content(prompt)

        st.chat_message("user").markdown(query)
        st.chat_message("assistant").markdown(response.text)


# resume-gemini-rag