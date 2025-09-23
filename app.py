# app.py

import streamlit as st
import os
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.chat_models import ChatOllama
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnableParallel, RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from operator import itemgetter

# --- Configuration ---
DB_PATH = "chroma_db"
DATA_PATH = "data"
EMBEDDING_MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"
LLM_MODEL_NAME = "phi3:3.8b"

# --- RAG Chain for Knowledge Base ---
@st.cache_resource
def get_rag_chain():
    """Initializes and returns the main RAG chain for the knowledge base."""
    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu', 'trust_remote_code': True}
    )
    db = Chroma(persist_directory=DB_PATH, embedding_function=embedding_model)
    retriever = db.as_retriever(search_kwargs={'k': 3})
    llm = ChatOllama(model=LLM_MODEL_NAME)
    
    template = "Answer the user's question based only on the following context:\n\nCONTEXT:\n{context}\n\nQUESTION:\n{question}"
    prompt = ChatPromptTemplate.from_template(template)

    rag_chain = (
        RunnableParallel(context=itemgetter("question") | retriever, question=itemgetter("question"))
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

# --- QA Chain for Single Document ---
@st.cache_resource
def get_qa_chain():
    """Initializes a simple QA chain for a single document context."""
    llm = ChatOllama(model=LLM_MODEL_NAME)
    template = "You are an assistant. Answer the question based ONLY on the context provided.\n\nCONTEXT:\n{context}\n\nQUESTION:\n{question}"
    prompt = ChatPromptTemplate.from_template(template)
    
    qa_chain = (
        {"context": itemgetter("context"), "question": itemgetter("question")}
        | prompt
        | llm
        | StrOutputParser()
    )
    return qa_chain

# --- Function to add documents to the permanent knowledge base ---
def add_documents_to_db(uploaded_files):
    """Saves, loads, splits, and adds documents to the persistent ChromaDB."""
    if not uploaded_files: return False
    if not os.path.exists(DATA_PATH): os.makedirs(DATA_PATH)
    
    # Save the uploaded files to the 'data' directory
    for uploaded_file in uploaded_files:
        file_path = os.path.join(DATA_PATH, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
    
    # --- FIX #1: Use DirectoryLoader to load all PDFs from the folder ---
    loader = DirectoryLoader(
        DATA_PATH,
        glob="*.pdf",
        loader_cls=PyPDFLoader,
    )
    docs = loader.load()
    if not docs:
        st.error("No documents could be loaded. Please check the files.")
        return False

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(docs)
    
    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu', 'trust_remote_code': True}
    )
    
    # --- FIX #2: Load existing DB and ADD new documents ---
    # This prevents overwriting the database on each upload.
    db = Chroma(persist_directory=DB_PATH, embedding_function=embedding_model)
    db.add_documents(chunks)
    db.persist()
    
    st.cache_resource.clear()
    return True


# --- Streamlit UI ---

st.set_page_config(page_title="Dual-Mode Chat Assistant", page_icon="🤖")
st.title("🤖 Dual-Mode Chat Assistant")

# Create two tabs
tab1, tab2 = st.tabs(["Chat with Knowledge Base", "Chat with a Single PDF"])

# --- Tab 1: Chat with the entire knowledge base (RAG Mode) ---
with tab1:
    st.header("Chat with All Documents (RAG)")
    st.write("Ask questions about any documents that have been permanently added to the knowledge base.")

    with st.expander("Add Documents to Knowledge Base"):
        uploaded_files = st.file_uploader(
            "Upload PDFs to add them permanently to the database.",
            accept_multiple_files=True, type="pdf", key="rag_uploader"
        )
        if st.button("Process and Add to DB"):
            if uploaded_files:
                with st.spinner("Processing documents..."):
                    if add_documents_to_db(uploaded_files):
                        st.success("Documents added to the permanent knowledge base!")
                    # Error is handled within the function
            else:
                st.warning("Please upload at least one PDF file.")

    # Initialize RAG chat history
    if "rag_messages" not in st.session_state:
        st.session_state.rag_messages = []

    for message in st.session_state.rag_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question about the knowledge base..."):
        st.session_state.rag_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                rag_chain = get_rag_chain()
                response = st.write_stream(rag_chain.stream({"question": prompt}))
                st.session_state.rag_messages.append({"role": "assistant", "content": response})
            except Exception as e:
                st.error(f"An error occurred: {e}")

# --- Tab 2: Chat with a single, temporarily uploaded PDF ---
with tab2:
    st.header("Chat with a Single PDF (In-Memory QA)")
    st.write("Upload a single PDF to ask questions about it directly. This file will not be saved to the permanent knowledge base.")

    single_pdf = st.file_uploader(
        "Upload a PDF for a temporary chat session.", 
        type="pdf", 
        key="qa_uploader"
    )

    if single_pdf:
        if "single_file_context" not in st.session_state or st.session_state.get("uploaded_filename") != single_pdf.name:
            with st.spinner("Reading your document..."):
                temp_file_path = os.path.join(".", single_pdf.name)
                with open(temp_file_path, "wb") as f:
                    f.write(single_pdf.getbuffer())
                
                loader = PyPDFLoader(temp_file_path)
                pages = loader.load_and_split()
                st.session_state.single_file_context = " ".join(p.page_content for p in pages)
                st.session_state.uploaded_filename = single_pdf.name
                os.remove(temp_file_path) 
                st.success(f"Ready to answer questions about **{single_pdf.name}**.")

    if "qa_messages" not in st.session_state:
        st.session_state.qa_messages = []

    for message in st.session_state.qa_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question about the uploaded PDF..."):
        st.session_state.qa_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if "single_file_context" not in st.session_state:
                st.warning("Please upload a PDF file first to start chatting.", icon="⚠️")
            else:
                try:
                    qa_chain = get_qa_chain()
                    chain_input = {"context": st.session_state.single_file_context, "question": prompt}
                    response = st.write_stream(qa_chain.stream(chain_input))
                    st.session_state.qa_messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    st.error(f"An error occurred: {e}")