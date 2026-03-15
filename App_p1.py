import os
import sys
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
import mysql.connector
from mysql.connector import Error

load_dotenv()

# ---------------------------------------------------------------------------
# 2a) PDF Text Extraction + Database Storage
# ---------------------------------------------------------------------------

def get_db_connection():
    """Create and return a MySQL database connection."""
    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "localhost"),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD", ""),
        database=os.getenv("DB_NAME", "chatbot_db")
    )


def setup_database():
    """Create the pdf_documents table if it does not already exist."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("CREATE DATABASE IF NOT EXISTS chatbot_db")
    cursor.execute("USE chatbot_db")
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS pdf_documents (
            id          INT AUTO_INCREMENT PRIMARY KEY,
            filename    VARCHAR(255)  NOT NULL,
            content     LONGTEXT,
            created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    cursor.close()
    conn.close()


def extract_and_store_pdfs(pdf_folder):
    """
    Iterate over every PDF in pdf_folder, extract its text with PyPDF2,
    store each document as a row in pdf_documents, and return the
    combined text of all documents.

    Parameters
    ----------
    pdf_folder : str
        Path to the folder that contains the PDF files.

    Returns
    -------
    str
        Concatenated raw text from all PDFs.
    """
    conn = get_db_connection()
    cursor = conn.cursor()

    all_text = ""
    pdf_files = [f for f in os.listdir(pdf_folder) if f.lower().endswith(".pdf")]

    if not pdf_files:
        print(f"[Warning] No PDF files found in '{pdf_folder}'.")
        cursor.close()
        conn.close()
        return all_text

    for filename in pdf_files:
        pdf_path = os.path.join(pdf_folder, filename)
        print(f"  Extracting: {filename}")
        try:
            reader = PdfReader(pdf_path)
            text = ""
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text

            # Store extracted text in the database
            cursor.execute(
                "INSERT INTO pdf_documents (filename, content) VALUES (%s, %s)",
                (filename, text)
            )
            conn.commit()

            all_text += text + "\n"
            print(f"    -> Stored {len(text):,} characters.")

        except Exception as exc:
            print(f"    -> Error processing '{filename}': {exc}")

    cursor.close()
    conn.close()
    return all_text


# ---------------------------------------------------------------------------
# 2b) Get Text Chunks
# ---------------------------------------------------------------------------

def get_text_chunks(text):
    """
    Split raw text into chunks of ~500 characters using LangChain's
    CharacterTextSplitter.

    Parameters
    ----------
    text : str
        The raw text to split.

    Returns
    -------
    list[str]
        List of text chunks.
    """
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=500,
        chunk_overlap=100,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    print(f"  Created {len(chunks)} text chunks.")
    return chunks


# ---------------------------------------------------------------------------
# 2c) Create Vector Datastore
# ---------------------------------------------------------------------------

def get_vectorstore(text_chunks):
    """
    Embed each text chunk with OpenAI Embeddings and store the results
    in a FAISS vector database.

    Parameters
    ----------
    text_chunks : list[str]
        Text chunks produced by get_text_chunks().

    Returns
    -------
    FAISS
        An in-memory FAISS vector store ready for similarity search.
    """
    print("  Generating OpenAI embeddings and building FAISS vector store...")
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    print("  Vector store ready.")
    return vectorstore


# ---------------------------------------------------------------------------
# 2d) Create a Conversation Chain
# ---------------------------------------------------------------------------

def get_conversation_chain(llm, vectorstore):
    """
    Build a ConversationalRetrievalChain that uses the provided LLM and
    retrieves relevant chunks from vectorstore to answer user questions.
    ConversationBufferMemory keeps track of the full chat history so the
    model can understand follow-up questions.

    Parameters
    ----------
    llm : BaseLanguageModel
        An instantiated LangChain LLM (e.g. ChatOpenAI).
    vectorstore : FAISS
        The vector store returned by get_vectorstore().

    Returns
    -------
    ConversationalRetrievalChain
    """
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        ),
        memory=memory
    )
    return conversation_chain


# ---------------------------------------------------------------------------
# 2e) Driver Function
# ---------------------------------------------------------------------------

def main():
    """
    Driver function:
      1. Sets up the database.
      2. Extracts text from all PDFs in the specified folder.
      3. Splits the text into chunks.
      4. Creates the FAISS vector store.
      5. Initialises the conversation chain.
      6. Loops, prompting the user for questions until they type 'exit'.
    """
    # ---- sanity checks ----
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not set. Add it to a .env file and retry.")
        sys.exit(1)

    # PDF folder: first CLI argument, or default to 'data'
    pdf_folder = sys.argv[1] if len(sys.argv) > 1 else "data"
    if not os.path.isdir(pdf_folder):
        print(f"Error: '{pdf_folder}' is not a valid directory.")
        sys.exit(1)

    # ---- pipeline ----
    print("\n[1/5] Setting up database...")
    setup_database()

    print(f"\n[2/5] Extracting text from PDFs in '{pdf_folder}'...")
    raw_text = extract_and_store_pdfs(pdf_folder)
    if not raw_text.strip():
        print("No text could be extracted. Exiting.")
        sys.exit(1)

    print("\n[3/5] Splitting text into chunks...")
    text_chunks = get_text_chunks(raw_text)

    print("\n[4/5] Creating vector store...")
    vectorstore = get_vectorstore(text_chunks)

    print("\n[5/5] Initialising conversation chain (ChatOpenAI)...")
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
    conversation_chain = get_conversation_chain(llm, vectorstore)

    # ---- Q&A loop ----
    print("\n" + "=" * 60)
    print("Chatbot is ready!  Type your question or 'exit' to quit.")
    print("=" * 60 + "\n")

    while True:
        user_question = input("You: ").strip()

        if not user_question:
            continue

        if user_question.lower() == "exit":
            print("Goodbye!")
            break

        try:
            response = conversation_chain({"question": user_question})
            answer = response.get("answer", "")
            print(f"\nBot: {answer}\n")
        except Exception as exc:
            print(f"\n[Error] {exc}\n")


if __name__ == "__main__":
    main()
