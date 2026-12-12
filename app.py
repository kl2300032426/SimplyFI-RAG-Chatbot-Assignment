"""Streamlit interface for the dataset-grounded chatbot."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_SIMILARITY_THRESHOLD,
    DatasetRAG,
    load_documents,
)

load_dotenv()

DATASET_PATH = Path(__file__).parent / "data" / "college_faq.csv"


@st.cache_resource(show_spinner="Loading the embedding model and building the search index...")
def build_rag(dataset_bytes: bytes, filename: str, embedding_model: str) -> DatasetRAG:
    documents = load_documents(dataset_bytes, filename)
    return DatasetRAG(documents, embedding_model=embedding_model)


st.set_page_config(page_title="Dataset Chatbot", page_icon="🎓", layout="wide")
st.title("🎓 College FAQ Chatbot")
st.caption("Ask questions about the selected dataset. Answers are grounded only in its records.")

with st.sidebar:
    st.header("Dataset and settings")
    uploaded_file = st.file_uploader("Upload your own CSV or JSON", type=["csv", "json"])
    if uploaded_file is None:
        dataset_bytes = DATASET_PATH.read_bytes()
        dataset_name = DATASET_PATH.name
    else:
        dataset_bytes = uploaded_file.getvalue()
        dataset_name = uploaded_file.name

    st.caption(f"Dataset: **{dataset_name}**")
    top_k = st.slider("Records to retrieve", min_value=1, max_value=8, value=4)
    threshold = st.slider(
        "Minimum similarity",
        min_value=0.0,
        max_value=0.8,
        value=DEFAULT_SIMILARITY_THRESHOLD,
        step=0.05,
        help="Questions below this cosine similarity receive the dataset-not-found response.",
    )
    embedding_model = st.text_input("Sentence Transformers model", value=DEFAULT_EMBEDDING_MODEL)
    chat_model = st.text_input("Groq chat model", value=os.getenv("GROQ_MODEL", DEFAULT_CHAT_MODEL))
    api_key = st.text_input(
        "Groq API key (or set GROQ_API_KEY in .env)",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
    )
    st.divider()
    st.caption("The API key is used only for Groq requests and is not saved by this app.")

cache_key = hashlib.sha256(dataset_bytes).hexdigest()
try:
    rag = build_rag(dataset_bytes, f"{cache_key}_{dataset_name}", embedding_model)
except Exception as error:
    st.error(f"Could not load or index this dataset: {error}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
if st.session_state.get("dataset_key") != cache_key:
    st.session_state.messages = []
    st.session_state.dataset_key = cache_key

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about the dataset")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the dataset and preparing an answer..."):
            try:
                result = rag.answer(
                    question,
                    groq_api_key=api_key or None,
                    model=chat_model,
                    top_k=top_k,
                    similarity_threshold=threshold,
                )
            except Exception as error:
                st.error(f"Could not generate an answer: {error}")
                st.stop()
        st.markdown(result.text)
        st.session_state.messages.append({"role": "assistant", "content": result.text})
