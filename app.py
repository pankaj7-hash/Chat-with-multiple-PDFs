import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

from groq import Groq

# --------------------------------------------------------------
# LOAD .env FILE
# --------------------------------------------------------------
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Streamlit UI
st.set_page_config(page_title="Chat with Multiple PDFs", layout="wide")
st.title("📄 Chat with Multiple PDFs")
st.caption("Built by **Pankaj Mahure**")

# Sidebar input for GROQ key (optional override)
user_api_key = st.sidebar.text_input("🔑 Enter GROQ API Key (optional):", type="password")
if user_api_key:
    GROQ_API_KEY = user_api_key

# Safety check
if not GROQ_API_KEY:
    st.error("❌ No GROQ API Key found.\nAdd it in `.env` or enter manually in the sidebar.")
    st.stop()

# Groq client
client = Groq(api_key=GROQ_API_KEY)

# --------------------------------------------------------------
# FUNCTION: Process PDFs into FAISS store
# --------------------------------------------------------------
def process_multiple_pdfs(uploaded_files):
    docs = []

    temp_dir = tempfile.mkdtemp()

    for file in uploaded_files:
        file_path = os.path.join(temp_dir, file.name)
        with open(file_path, "wb") as f:
            f.write(file.read())

        loader = PyPDFLoader(file_path)
        docs.extend(loader.load())

    # Split text
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(docs)

    # Embeddings
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Create FAISS index in memory
    vector_store = FAISS.from_documents(chunks, embedding_model)
    return vector_store

# --------------------------------------------------------------
# FUNCTION: Ask Question to LLM
# --------------------------------------------------------------
def ask_groq(question, context):
    prompt = f"""You are a helpful PDF-based assistant.
Use ONLY the information from the documents below.

Context:
{context}

Question:
{question}

Answer clearly and concisely.
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=300
    )

    return response.choices[0].message.content

# --------------------------------------------------------------
# MAIN APP UI
# --------------------------------------------------------------
uploaded_pdfs = st.file_uploader("📥 Upload Multiple PDFs", type=["pdf"], accept_multiple_files=True)

if uploaded_pdfs:
    if st.button("📚 Process PDFs"):
        with st.spinner("Processing PDFs..."):
            try:
                vector_db = process_multiple_pdfs(uploaded_pdfs)
                st.success("🎉 PDFs processed successfully! You can now ask questions.")
                st.session_state["vector_db"] = vector_db
            except Exception as e:
                st.error(f"❌ Error processing PDFs: {e}")

# Question input
if "vector_db" in st.session_state:
    query = st.text_input("💬 Ask a question from the PDFs:")

    if query:
        with st.spinner("Generating answer..."):
            try:
                # Retrieve top matches
                docs = st.session_state["vector_db"].similarity_search(query, k=3)
                context = "\n\n".join([d.page_content for d in docs])

                answer = ask_groq(query, context)
                st.write("### ✅ Answer:")
                st.write(answer)

            except Exception as e:
                st.error(f"❌ Error answering: {e}")

# Footer
st.markdown("---")
st.markdown("💡 *App built by **Pankaj Mahure***")
