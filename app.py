
import streamlit as st
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="AI Book Assistant",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------
# CUSTOM CSS
# --------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #f7f8fc;
}

.main-title {
    font-size: 36px;
    font-weight: 700;
    color: #2563eb;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
}

.document-card {
    background-color: white;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
    margin-bottom: 10px;
}

.status {
    color: #16a34a;
    font-weight: bold;
}

div.stButton > button {
    border-radius: 8px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# EMBEDDING MODEL
# --------------------------------

@st.cache_resource
def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# --------------------------------
# CHROMA DATABASE
# --------------------------------

@st.cache_resource
def get_vectorstore():

    return Chroma(
        persist_directory="chroma_db",
        embedding_function=get_embeddings()
    )


# --------------------------------
# LLM
# --------------------------------

@st.cache_resource
def get_llm():

    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0
    )


# --------------------------------
# GET EXISTING DOCUMENTS
# --------------------------------

def get_existing_documents():

    vectorstore = get_vectorstore()

    data = vectorstore.get(
        include=["metadatas"]
    )

    documents = {}

    for metadata in data.get("metadatas", []):

        if metadata:

            source = metadata.get("source", "Unknown document")

            filename = Path(source).name

            documents[filename] = documents.get(filename, 0) + 1

    return documents


# --------------------------------
# ADD NEW PDF DOCUMENTS
# --------------------------------

def process_documents(uploaded_files):

    all_docs = []

    for uploaded_file in uploaded_files:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            temp_file.write(uploaded_file.getvalue())

            temp_path = temp_file.name

        try:

            loader = PyPDFLoader(temp_path)

            docs = loader.load()

            for doc in docs:

                doc.metadata["source"] = uploaded_file.name

            all_docs.extend(docs)

        finally:

            os.remove(temp_path)


    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(all_docs)

    if chunks:

        vectorstore = get_vectorstore()

        vectorstore.add_documents(chunks)

    return len(chunks)


# --------------------------------
# ASK QUESTION
# --------------------------------

def ask_question(query):

    vectorstore = get_vectorstore()

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5
        }
    )

    docs = retriever.invoke(query)

    if not docs:

        return "I could not find the answer in the document.", []

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = ChatPromptTemplate.from_messages([

        (
            "system",
            """You are a helpful AI assistant.

            Use ONLY the provided context to answer.

            If the answer is not present in the context,
            say: "I could not find the answer in the document."
            """
        ),

        (
            "human",
            """Context:
            {context}

            Question:
            {question}
            """
        )
    ])

    final_prompt = prompt.invoke({

        "context": context,
        "question": query

    })

    response = get_llm().invoke(final_prompt)

    sources = []

    for doc in docs:

        filename = doc.metadata.get(
            "source", "Unknown"
        )

        page = doc.metadata.get("page")

        label = Path(filename).name

        if isinstance(page, int):
            label += f" - Page {page + 1}"

        if label not in sources:
            sources.append(label)

    return response.content, sources


# --------------------------------
# SIDEBAR
# --------------------------------

with st.sidebar:

    st.title("📖 AI Book Assistant")

    st.caption("Your personal document knowledge base")

    st.divider()

    st.subheader("📂 Document Library")

    try:

        existing_documents = get_existing_documents()

        if existing_documents:

            st.success(
                f"{len(existing_documents)} document(s) available"
            )

            for filename, chunks in existing_documents.items():

                with st.container(border=True):

                    col1, col2 = st.columns([1, 4])

                    with col1:
                        st.write("📄")

                    with col2:
                        st.write(f"**{filename}**")
                        st.caption(f"{chunks} text chunks")

        else:

            st.info("No documents found in your database.")

    except Exception as e:

        existing_documents = {}

        st.warning(f"Could not read document library: {e}")


    st.divider()

    st.subheader("➕ Upload New Documents")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button(
        "Add Documents to Library",
        use_container_width=True
    ):

        if uploaded_files:

            with st.spinner("Processing your documents..."):

                try:

                    chunks = process_documents(uploaded_files)

                    st.success(
                        f"Successfully added {chunks} chunks!"
                    )

                    st.rerun()

                except Exception as e:

                    st.error(f"Error: {e}")

        else:

            st.warning("Please select a PDF first.")


    st.divider()

    st.caption("⚙️ System Information")

    st.caption("Embedding: all-MiniLM-L6-v2")

    st.caption("Vector DB: ChromaDB")

    st.caption("Retriever: MMR")


    if st.button("🗑️ Clear Chat History", use_container_width=True):

        st.session_state.messages = []

        st.rerun()


# --------------------------------
# MAIN DASHBOARD
# --------------------------------

st.markdown(
    '<p class="main-title">📖 AI Document Assistant</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Upload books, explore your knowledge base, and chat with your documents.</p>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------
# DASHBOARD METRICS
# --------------------------------

try:

    documents = get_existing_documents()

    total_documents = len(documents)

    total_chunks = sum(documents.values())

except Exception:

    documents = {}

    total_documents = 0

    total_chunks = 0


col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "📚 Total Documents",
        total_documents
    )

with col2:

    st.metric(
        "🧩 Total Text Chunks",
        total_chunks
    )

with col3:

    st.metric(
        "🤖 AI Model",
        "GPT OSS 20B"
    )


st.divider()


# --------------------------------
# MAIN TABS
# --------------------------------

tab1, tab2 = st.tabs([
    "💬 Chat with Documents",
    "📂 My Library"
])


# --------------------------------
# CHAT TAB
# --------------------------------

with tab1:

    st.subheader("Ask Your Documents")

    st.caption(
        "Ask questions and get answers based on your uploaded books."
    )

    if "messages" not in st.session_state:

        st.session_state.messages = []


    # Display chat history

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):

                with st.expander("📄 View Sources"):

                    for source in message["sources"]:

                        st.write(f"• {source}")


    query = st.chat_input(
        "Ask something about your documents..."
    )


    if query:

        st.session_state.messages.append({

            "role": "user",
            "content": query

        })

        with st.chat_message("user"):

            st.markdown(query)


        with st.chat_message("assistant"):

            with st.spinner("Searching your knowledge base..."):

                try:

                    answer, sources = ask_question(query)

                    st.markdown(answer)

                    if sources:

                        with st.expander("📄 Retrieved Sources"):

                            for source in sources:

                                st.write(f"• {source}")


                    st.session_state.messages.append({

                        "role": "assistant",
                        "content": answer,
                        "sources": sources

                    })

                except Exception as e:

                    st.error(f"Something went wrong: {e}")


# --------------------------------
# LIBRARY TAB
# --------------------------------

with tab2:

    st.subheader("📚 Your Document Library")

    st.write(
        "All documents currently indexed in your ChromaDB database."
    )

    if documents:

        for filename, chunks in documents.items():

            with st.container(border=True):

                col1, col2, col3 = st.columns([1, 5, 2])

                with col1:

                    st.markdown("### 📄")

                with col2:

                    st.write(f"**{filename}**")

                    st.caption("Available in ChromaDB")

                with col3:

                    st.metric("Chunks", chunks)

    else:

        st.info(
            "Your document library is empty. Upload a PDF from the sidebar."
        )
