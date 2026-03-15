"""
Part 2 & 3: Q&A Chatbot using Open-Source Models + Streamlit Web Interface

Replaces all OpenAI components with free, local alternatives:
  - Embeddings : sentence-transformers/all-MiniLM-L6-v2  (HuggingFace)
  - LLM        : google/flan-t5-base via HuggingFacePipeline (runs on CPU)
  - Vector DB  : FAISS (same as Part 1)

Also includes SQLite storage for extracted text (Section 2a) and
persistent chat history (Section 4c), plus 'exit' handling (Section 2e).
"""

import streamlit as st
from PyPDF2 import PdfReader
from bs4 import BeautifulSoup
import os
import sqlite3
from datetime import datetime

from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationalRetrievalChain
from htmlTemplates import css, bot_template, user_template
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "chatbot_opensource.db"
)


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------

def init_db():
    """Create tables for extracted documents and chat history if they don't exist."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT,
            raw_text TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role TEXT,
            message TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def store_document(source: str, raw_text: str):
    """Insert extracted document text into the database."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO documents (source, raw_text, created_at) VALUES (?, ?, ?)",
        (source, raw_text, datetime.now()),
    )
    conn.commit()
    conn.close()


def store_chat_message(role: str, message: str):
    """Persist a single chat message to the database."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO chat_history (role, message, created_at) VALUES (?, ?, ?)",
        (role, message, datetime.now()),
    )
    conn.commit()
    conn.close()


def load_chat_history():
    """Load all past chat messages from the database (oldest first)."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT role, message FROM chat_history ORDER BY id ASC")
    rows = c.fetchall()
    conn.close()
    return rows


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def get_pdf_text(pdf_docs):
    """Extract text from uploaded PDF files and store each in the DB."""
    text = ""
    for pdf in pdf_docs:
        doc_text = ""
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                doc_text += page_text
        if doc_text:
            store_document(source=pdf.name, raw_text=doc_text)
            text += doc_text
    return text


def get_html_text(html_folder):
    """Extract text from HTML files in a folder and store each in the DB."""
    text = ""
    if not os.path.isdir(html_folder):
        return text
    for filename in sorted(os.listdir(html_folder)):
        if not filename.endswith(".html"):
            continue
        filepath = os.path.join(html_folder, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
            for tag in soup(["script", "style"]):
                tag.decompose()
            page_text = soup.get_text(separator="\n", strip=True)
        if page_text:
            store_document(source=filename, raw_text=page_text)
            text += f"\n\n--- {filename} ---\n\n{page_text}"
    return text


# ---------------------------------------------------------------------------
# Chunking / Embedding / Chain
# ---------------------------------------------------------------------------

def get_text_chunks(text):
    """Split raw text into chunks of ~500 characters with 100-char overlap."""
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=500,
        chunk_overlap=100,
        length_function=len,
    )
    return text_splitter.split_text(text)


def get_vectorstore(text_chunks):
    """Create a FAISS vector store using local HuggingFace MiniLM embeddings."""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return FAISS.from_texts(texts=text_chunks, embedding=embeddings)


def get_conversation_chain(vectorstore):
    """Build a ConversationalRetrievalChain with a local Flan-T5 LLM."""
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        temperature=0.7,
        do_sample=True,
    )
    llm = HuggingFacePipeline(pipeline=pipe)

    memory = ConversationBufferMemory(
        memory_key="chat_history", return_messages=True
    )
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(
            search_type="similarity", search_kwargs={"k": 4}
        ),
        memory=memory,
    )


# ---------------------------------------------------------------------------
# Chat handling
# ---------------------------------------------------------------------------

def clean_bot_response(text):
    """Strip leaked prompt template from the beginning of local-LLM responses."""
    markers = [
        "Helpful Answer:",
        "helpful answer:",
        "Answer:",
    ]
    for marker in markers:
        idx = text.find(marker)
        if idx != -1:
            text = text[idx + len(marker) :].strip()
            break
    prompt_leak = "Use the following pieces of context"
    if text.startswith(prompt_leak):
        nl = text.find("\n\n")
        if nl != -1:
            text = text[nl:].strip()
    return text


def handle_userinput(user_question):
    """Run the question through the chain, persist messages, and render history."""
    response = st.session_state.conversation({"question": user_question})
    st.session_state.chat_history = response["chat_history"]

    latest_user = response["chat_history"][-2].content
    latest_bot = clean_bot_response(response["chat_history"][-1].content)
    store_chat_message("user", latest_user)
    store_chat_message("bot", latest_bot)

    for i, message in enumerate(st.session_state.chat_history):
        if i % 2 == 0:
            st.write(
                user_template.replace("{{MSG}}", message.content),
                unsafe_allow_html=True,
            )
        else:
            cleaned = clean_bot_response(message.content)
            st.write(
                bot_template.replace("{{MSG}}", cleaned),
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Driver / main
# ---------------------------------------------------------------------------

def main():
    init_db()

    st.set_page_config(
        page_title="Chat with PDFs (Open-Source)", page_icon=":robot_face:"
    )
    st.write(css, unsafe_allow_html=True)

    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = None

    st.header("Chat with PDFs :robot_face: (Open-Source)")
    st.caption("Powered by HuggingFace sentence-transformers + Flan-T5")

    user_question = st.text_input(
        "Ask questions about your documents (type 'exit' to clear session):"
    )

    if user_question:
        if user_question.strip().lower() == "exit":
            st.session_state.conversation = None
            st.session_state.chat_history = None
            st.info("Session cleared. Upload new documents to start again.")
        elif st.session_state.conversation is not None:
            handle_userinput(user_question)
        else:
            st.warning("Please upload and process documents first using the sidebar.")

    # -- Sidebar: document upload & processing --
    with st.sidebar:
        st.subheader("Your documents")

        pdf_docs = st.file_uploader(
            "Upload your PDFs here and click on 'Process'",
            accept_multiple_files=True,
            type=["pdf"],
        )

        load_html = st.checkbox(
            "Include ADS documentation (HTML files from ads_data_html)"
        )

        if st.button("Process"):
            with st.spinner("Processing (model download may take a moment)..."):
                raw_text = ""

                if pdf_docs:
                    raw_text += get_pdf_text(pdf_docs)

                if load_html:
                    html_folder = os.path.join(
                        os.path.dirname(os.path.abspath(__file__)), "ads_data_html"
                    )
                    html_text = get_html_text(html_folder)
                    if html_text:
                        raw_text += html_text
                    else:
                        st.warning(
                            "No HTML files found in ads_data_html/. "
                            "Make sure the folder exists."
                        )

                if not raw_text.strip():
                    st.error(
                        "No text extracted. Upload PDFs or check the HTML data checkbox."
                    )
                    return

                text_chunks = get_text_chunks(raw_text)
                st.info(f"Created {len(text_chunks)} text chunks.")

                vectorstore = get_vectorstore(text_chunks)

                st.session_state.conversation = get_conversation_chain(vectorstore)
                st.success("Documents processed! You can now ask questions.")

        # -- Show saved chat history from DB --
        st.divider()
        st.subheader("Saved Chat History")
        if st.button("Load previous chats"):
            saved = load_chat_history()
            if saved:
                for role, msg in saved:
                    label = "**You:**" if role == "user" else "**Bot:**"
                    st.markdown(f"{label} {msg}")
            else:
                st.info("No saved chat history yet.")


if __name__ == "__main__":
    main()
