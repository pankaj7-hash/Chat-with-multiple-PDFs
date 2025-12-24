📄 Chat with Multiple PDFs

Chat with Multiple PDFs is a Streamlit-based web application that allows users to upload multiple PDF documents and ask questions directly from their content. The app uses FAISS for efficient vector search, HuggingFace embeddings for semantic understanding, and Groq LLMs to generate accurate, context-aware answers based only on the uploaded PDFs.

🚀 Features

📥 Upload multiple PDF files

🔍 Semantic search using FAISS vector database

🤖 Accurate answers using Groq LLM

🧠 Uses HuggingFace sentence-transformer embeddings

⚡ Fast and interactive Streamlit UI

🔑 Secure API key handling via .env or sidebar input

🛠️ Tech Stack

Python

Streamlit

LangChain

FAISS

HuggingFace Transformers

Groq API

📂 Project Workflow

Upload one or more PDF files

PDFs are split into text chunks

Chunks are converted into embeddings



🧪 Example Use Cases

Academic research papers

Policy documents

Technical manuals

Reports and PDFs for quick insights

👨‍💻 Author

Pankaj Mahure
📌 Aspiring Data Scientist | Python | SQL | NLP | ML


📜 License

This project is for educational purposes.

📁 Screenshots Folder Structure
project-root/
│
├── screenshots/
│   ├── home.png
│   ├── upload.png
│   ├── chat.png
│   └── api_key.png

FAISS stores and retrieves relevant chunks

Groq LLM generates answers based on retrieved context
