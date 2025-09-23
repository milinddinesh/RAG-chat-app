# db.py

import os
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# --- Configuration ---
# Define paths for the source documents and the persistent database
DATA_PATH = "data"
DB_PATH = "chroma_db"

def create_vector_db():
    """
    Creates and persists a Chroma vector database from PDF documents.
    """
    # Check if the data directory exists
    if not os.path.exists(DATA_PATH):
        print(f"Error: Data directory '{DATA_PATH}' not found.")
        return

    print("Loading documents from PDF files...")
    # Use DirectoryLoader to load all PDF files from the 'data' directory
    loader = DirectoryLoader(
        DATA_PATH,
        glob="*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
        use_multithreading=True
    )
    documents = loader.load()
    
    if not documents:
        print("No PDF documents found in the 'data' directory. Exiting.")
        return

    print(f"Loaded {len(documents)} document(s).")

    print("Splitting documents into chunks...")
    # Use a text splitter to break documents into smaller, manageable chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(documents)
    print(f"Split documents into {len(chunks)} chunks.")

    print("Initializing embedding model...")
    # Initialize the embedding model. This will run on the CPU.
    # Nomic-embed-text requires a trust_remote_code flag.
    embedding_model = HuggingFaceEmbeddings(
        model_name="nomic-ai/nomic-embed-text-v1.5",
        model_kwargs={'device': 'cpu', 'trust_remote_code': True}
    )

    print("Creating and persisting the vector database...")
    # Create the Chroma vector store from the document chunks
    db = Chroma.from_documents(
        chunks,
        embedding_model,
        persist_directory=DB_PATH
    )
    print(f"Vector database created successfully at '{DB_PATH}'.")


if __name__ == "__main__":
    create_vector_db()