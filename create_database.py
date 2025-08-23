from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize Pinecone
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

# Pinecone index name (make sure it's created in Pinecone console or via code)
INDEX_NAME = "ragnewapp"

def ensure_index():
    """Ensure Pinecone index exists, otherwise create it."""
    existing_indexes = [index["name"] for index in pc.list_indexes()]
    if INDEX_NAME not in existing_indexes:
        print(f"[INFO] Creating Pinecone index: {INDEX_NAME}")
        pc.create_index(
            name=INDEX_NAME,
            dimension=1536,  # matches text-embedding-3-small
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
    else:
        print(f"[INFO] Using existing Pinecone index: {INDEX_NAME}")

def load_pdf(pdf_path: str):
    """Load PDF and return documents."""
    try:
        loader = PyPDFLoader(pdf_path)
        return loader.load()
    except Exception as e:
        raise ValueError(f"Failed to load PDF: {str(e)}")

def split_text(documents: list[Document]):
    """Split documents into chunks for embeddings."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=100,
        length_function=len,
        add_start_index=True,
    )
    return text_splitter.split_documents(documents)

def save_to_pinecone(chunks: list[Document]):
    """Save chunks to Pinecone vector database."""
    try:
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        vectorstore = PineconeVectorStore.from_documents(
            chunks,
            embedding=embeddings,
            index_name=INDEX_NAME
        )
        print("[INFO] Pinecone DB updated successfully.")
        return vectorstore
    except Exception as e:
        print(f"[ERROR] Pinecone save failed: {e}")
        raise

def ingest_pdf(pdf_path: str):
    """Full pipeline: load, split, and store PDF into Pinecone DB."""
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY not found. Please set it in environment variables.")
    if not os.getenv("PINECONE_API_KEY"):
        raise ValueError("PINECONE_API_KEY not found. Please set it in environment variables.")

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    print(f"[INFO] Ensuring Pinecone index: {INDEX_NAME}")
    ensure_index()

    print(f"[INFO] Loading PDF: {pdf_path}")
    documents = load_pdf(pdf_path)
    
    print(f"[INFO] Splitting into chunks...")
    chunks = split_text(documents)
    
    print(f"[INFO] Saving {len(chunks)} chunks into Pinecone DB...")
    save_to_pinecone(chunks)
    
    return f"✅ Added {len(chunks)} chunks from {os.path.basename(pdf_path)}"
