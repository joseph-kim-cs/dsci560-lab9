# DSCI-560 Lab 9 — Custom Q&A Chatbot

A PDF/HTML Q&A chatbot built with LangChain, FAISS, and Streamlit. Two versions are provided:

| File | LLM | Embeddings | API Key? |
|---|---|---|---|
| `app.py` | OpenAI GPT-3.5 | OpenAI Embeddings | Yes |
| `app_opensource.py` | Google Flan-T5 (local) | sentence-transformers/all-MiniLM-L6-v2 (local) | No |

## Architecture

```
PDF / HTML files
      │
      ▼
 Text Extraction  ──►  SQLite DB (raw text storage)
      │
      ▼
 CharacterTextSplitter (chunk_size=500, overlap=100)
      │
      ▼
 Embedding Model  ──►  FAISS Vector Store
      │
      ▼
 ConversationalRetrievalChain + ConversationBufferMemory
      │
      ▼
 Streamlit Web UI (chat window + sidebar PDF upload)
      │
      ▼
 SQLite DB (persistent chat history)
```

## Requirements

Python 3.10+ recommended. Install dependencies:

```bash
pip install -r requirements.txt
```

### Dependencies

- `streamlit` — Web UI framework
- `python-dotenv` — Load `.env` variables
- `PyPDF2` — PDF text extraction
- `beautifulsoup4` — HTML text extraction
- `langchain`, `langchain-core`, `langchain-community` — LLM orchestration
- `langchain-openai` — OpenAI embeddings and chat models (Part 1)
- `langchain-huggingface` — HuggingFace embeddings and pipeline (Part 2)
- `faiss-cpu` — FAISS vector database
- `openai` — OpenAI API client
- `sentence-transformers` — Local embedding models
- `transformers`, `torch`, `accelerate` — Local LLM inference

## Setup

### Part 1 — OpenAI Version (`app.py`)

1. Create a `.env` file in this folder:
   ```
   OPENAI_API_KEY=sk-your-key-here
   ```
2. Run:
   ```bash
   streamlit run app.py
   ```

### Part 2 — Open-Source Version (`app_opensource.py`)

No API key needed. Models are downloaded automatically on first run.

```bash
streamlit run app_opensource.py
```

## Usage

1. Open the Streamlit app in your browser (default: `http://localhost:8501`).
2. **Sidebar → Upload PDFs**: Upload one or multiple PDF documents.
3. **Sidebar → Checkbox**: Optionally include the ADS HTML documentation from `ads_data_html/`.
4. **Sidebar → Process**: Click to extract text, create chunks, generate embeddings, and build the vector store.
5. **Main area → Ask a question**: Type a question about the documents.
6. **Type `exit`**: Clears the current session and conversation memory.
7. **Sidebar → Load previous chats**: View persisted chat history from the SQLite database.

## File Structure

```
DSCI560_Lab6/
├── app.py                  # Part 1: OpenAI chatbot + web UI
├── app_opensource.py        # Part 2: Open-source chatbot + web UI
├── htmlTemplates.py         # HTML/CSS templates for chat messages
├── requirements.txt         # Python dependencies
├── readme.md                # This file
├── .env.example             # Template for OpenAI API key
└── ads_data_html/           # Source data (ADS installation guides)
    ├── Release_Notes.html
    ├── Quick_Install-Windows.html
    ├── Quick_Install-Linux.html
    └── Quick_Install_and_License_Setup.html
```

## Data Storage

- **SQLite `documents` table**: Stores raw extracted text from each PDF/HTML file with source name and timestamp.
- **SQLite `chat_history` table**: Persists every user question and bot response for later retrieval.
- **FAISS index**: In-memory vector store for semantic similarity search over text chunks.
