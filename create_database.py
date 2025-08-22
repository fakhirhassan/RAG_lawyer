# create_database.py
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Safer path handling
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma")

def load_pdf(pdf_path: str):
    """Load PDF and return documents."""
    loader = PyPDFLoader(pdf_path)
    return loader.load()

def split_text(documents: list[Document]):
    """Split documents into chunks for embeddings."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=100,
        length_function=len,
        add_start_index=True,
    )
    return text_splitter.split_documents(documents)

def save_to_chroma(chunks: list[Document]):
    """Save chunks to Chroma database."""
    if os.path.exists(CHROMA_PATH):
        print(f"[INFO] Chroma DB found at {CHROMA_PATH}, adding new documents...")
        db = Chroma(persist_directory=CHROMA_PATH, embedding_function=OpenAIEmbeddings())
        db.add_documents(chunks)
    else:
        print(f"[INFO] Creating new Chroma DB at {CHROMA_PATH}...")
        db = Chroma.from_documents(chunks, OpenAIEmbeddings(), persist_directory=CHROMA_PATH)
    db.persist()
    print("[INFO] Chroma DB updated successfully.")
    return db

def ingest_pdf(pdf_path: str):
    """Full pipeline: load, split, and store PDF into Chroma DB."""
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY not found. Please set it in environment variables.")
    
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    print(f"[INFO] Loading PDF: {pdf_path}")
    documents = load_pdf(pdf_path)
    
    print(f"[INFO] Splitting into chunks...")
    chunks = split_text(documents)
    
    print(f"[INFO] Saving {len(chunks)} chunks into Chroma DB...")
    db = save_to_chroma(chunks)
    
    return f"✅ Added {len(chunks)} chunks from {os.path.basename(pdf_path)}"
