
-----

# Dual-Mode PDF Chat Assistant 🤖

This is a web-based chat application built with Streamlit and LangChain that allows you to interact with your PDF documents in two distinct ways. You can either chat with a large, persistent knowledge base of multiple documents or have a focused, in-memory conversation with a single uploaded PDF.

The application runs entirely on your local machine, utilizing a local LLM via Ollama.

-----

## Features ✨

  * **Dual-Mode Interface:** Switch seamlessly between two modes using a clean, tabbed interface.
      * **RAG Mode:** Chat with a persistent knowledge base built from multiple PDF documents.
      * **Single-File QA Mode:** Upload a single PDF for a temporary, isolated chat session.
  * **Persistent Knowledge Base:** Documents uploaded in RAG mode are vectorized and permanently stored in a ChromaDB vector database.
  * **In-Memory Chat:** Files uploaded in the single-file QA mode are processed in memory, ensuring the conversation is strictly limited to that document's content without affecting your permanent knowledge base.
  * **Streaming Responses:** The AI's responses are streamed in real-time, providing a dynamic and interactive user experience.
  * **Local First:** The entire stack, from the language model (Phi-3) to the vector database (ChromaDB), runs on your local machine using Ollama. No external APIs are needed.

-----

## Tech Stack 🛠️

  * **Web Framework:** Streamlit
  * **LLM Orchestration:** LangChain
  * **LLM Serving:** Ollama
  * **Language Model (LLM):** `phi3:3.8b`
  * **Embedding Model:** `nomic-embed-text`
  * **Vector Database:** ChromaDB
  * **PDF Handling:** `PyPDFLoader` / `DirectoryLoader`

-----

## 🚀 Setup and Installation

### Prerequisites

  * Python 3.8+
  * [Ollama](https://ollama.com/) installed and running on your machine.

### Step 1: Clone the Repository

```bash
git clone <your-repository-url>
cd <your-repository-name>
```

### Step 2: Install Dependencies

Install all the required Python packages using the `requirements.txt` file.

```bash
pip install -r requirements.txt
```

### Step 3: Set Up Ollama and Download Models

Ensure the Ollama application is running. Then, pull the required LLM from the terminal:

```bash
ollama pull phi3:3.8b
```

The embedding model (`nomic-embed-text`) will be downloaded automatically by the application on its first run.

### Step 4: Run the Application

Launch the Streamlit application by running the following command in your terminal:

```bash
streamlit run app.py
```

Your web browser should automatically open with the chat interface. The `data/` and `chroma_db/` directories will be created automatically when you first process a document.

-----

## How to Use the App

The application interface is divided into two main tabs, each serving a different purpose.

### \#\# Chat with Knowledge Base (RAG Mode)

This is the default mode for querying all the documents you have processed.

1.  **Add Documents:** To build your knowledge base, use the file uploader under the **"Add Documents to Knowledge Base"** section.
2.  **Process:** Upload one or more PDFs and click the **"Process and Add to DB"** button. The app will vectorize these documents and save them permanently in the `chroma_db` folder.
3.  **Chat:** Ask questions in the chat input at the bottom. The AI will retrieve relevant information from any of the documents in the knowledge base to form an answer.

### \#\# Chat with a Single PDF (In-Memory QA Mode)

Use this mode for a focused, temporary conversation about one specific document.

1.  **Upload a File:** Use the file uploader at the top of this tab to select a single PDF. The app will read its content into memory for the current session.
2.  **Confirmation:** You will see a success message indicating that the app is ready to answer questions about the specific file.
3.  **Chat:** Ask questions in the chat input. The AI's context is strictly limited to the content of this single uploaded file, ignoring the main knowledge base. **This file will not be saved permanently.**

-----

## Project Structure

```
/
|-- app.py              # The main Streamlit application script
|-- requirements.txt      # Python dependencies
|-- data/                 # (Auto-created) Stores PDFs for the permanent knowledge base
|-- chroma_db/            # (Auto-created) Stores the persistent vector database
|-- README.md             # This file
```