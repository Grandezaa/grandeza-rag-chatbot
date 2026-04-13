# Grandeza — RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with FAISS vector search and Groq LLM, deployed via Streamlit.

## Features

- PDF document ingestion and chunking
- FAISS vector index for semantic search
- Groq LLM (LLaMA 3.3 70B) for answer generation
- Streamlit chat interface

## Tech Stack

- Python, Streamlit
- FAISS, Sentence Transformers (`all-MiniLM-L6-v2`)
- Groq API

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Add your Groq API key to `.streamlit/secrets.toml`:
   ```toml
   [grok]
   api_key = "your_groq_api_key"
   ```

3. Place PDF documents in the `docs/` folder, then build the index:
   ```bash
   python Backend.py
   ```

4. Run the app:
   ```bash
   streamlit run Frontend.py
   ```
