# 📚 AI Book Assistant

**Chat with your books, research papers, and PDF documents using Retrieval-Augmented Generation (RAG).**

AI Book Assistant is an AI-powered document question-answering application that lets users upload PDF books and interact with their content using natural language. It combines semantic search, vector embeddings, a persistent ChromaDB knowledge base, and a Groq-hosted Large Language Model (LLM) to retrieve relevant document information and generate context-aware answers.

Instead of manually searching lengthy books and technical documents, users can ask questions and receive answers grounded in retrieved document content, with source document and page references where available.

**Built with:** Python · Streamlit · LangChain · Hugging Face Embeddings · ChromaDB · Groq

---

## ✨ Key Features

- **PDF Document Upload:** Upload multiple PDF books, notes, and research documents.
- **Document Processing:** Extract text and metadata from PDFs using PyPDFLoader.
- **Intelligent Text Chunking:** Split documents into smaller overlapping chunks.
- **Semantic Search:** Generate vector embeddings using Sentence Transformers.
- **Persistent Vector Database:** Store document embeddings locally using ChromaDB.
- **MMR Retrieval:** Retrieve relevant and diverse document chunks using Maximum Marginal Relevance.
- **RAG-Based Question Answering:** Generate answers using retrieved document context.
- **Source References:** Display source filenames and corresponding page numbers.
- **Interactive Chat Interface:** Ask questions through a conversational Streamlit interface.
- **Document Library:** View indexed documents and their chunk counts.
- **Multiple Document Support:** Add new PDF documents to the existing knowledge base.
- **Command-Line Interface:** Query the existing vector database through the terminal.

---

## 🧠 End-to-End Workflow & Architecture

The system has two connected workflows: an **offline/document-ingestion workflow** that builds the searchable knowledge base, and an **online/question-answering workflow** that retrieves information from it.

### Complete RAG Pipeline

```mermaid
flowchart TD
    A["01 · PDF Document Upload<br/>Streamlit File Uploader"] 
    --> B["02 · Document Loading<br/>PyPDFLoader"]
    --> C["03 · Text & Metadata Extraction<br/>Page Content · Source · Page"]
    --> D["04 · Text Preprocessing & Chunking<br/>RecursiveCharacterTextSplitter<br/>Chunk Size: 1000 · Overlap: 200"]
    --> E["05 · Embedding Generation<br/>Hugging Face<br/>all-MiniLM-L6-v2"]
    --> F["06 · Vector Storage<br/>ChromaDB · Persistent Directory"]
    F --> G["07 · User Question<br/>Natural-Language Query"]
    G --> H["08 · Relevant-Chunk Retrieval<br/>MMR Retriever<br/>k=4 · fetch_k=10 · lambda=0.5"]
    F --> H
    H --> I["09 · Context Construction<br/>Retrieved Chunks + User Question"]
    I --> J["10 · LLM Inference<br/>Groq · openai/gpt-oss-20b"]
    J --> K["11 · Grounded Answer Generation<br/>Context-Constrained Prompt"]
    K --> L["12 · Response & Sources<br/>Streamlit Chat Interface"]
    H --> L
```

### Pipeline Stages — What Happens and Why

| Stage | Component / Technology | What it does |
|---|---|---|
| 01. PDF Upload | Streamlit | Accepts one or more PDF files from the user. |
| 02. Document Loading | PyPDFLoader | Loads PDF pages as LangChain documents. |
| 03. Extraction | Page content and metadata | Preserves extracted text and source/page metadata used for references. |
| 04. Chunking | RecursiveCharacterTextSplitter | Splits long text into 1000-character chunks with 200-character overlap. |
| 05. Embeddings | all-MiniLM-L6-v2 | Converts text chunks into numerical vectors for semantic retrieval. |
| 06. Vector Storage | ChromaDB | Stores vectors, text, and metadata in the persistent `chroma_db/` directory. |
| 07. User Query | Streamlit chat | Captures a natural-language question. |
| 08. Retrieval | MMR | Selects up to four relevant and diverse chunks from ten candidates. |
| 09. Context Building | Prompt construction | Combines retrieved text with the user's question. |
| 10. LLM Inference | Groq / GPT-OSS-20B | Generates a response from the supplied context. |
| 11. Answer Generation | Context-grounded prompt | Instructs the model to answer from context and say when the answer is not found. |
| 12. Response | Streamlit | Displays the answer and available source document/page references. |

### Document Ingestion Flow

```mermaid
flowchart TD
    A["PDF Files"] --> B["PyPDFLoader"]
    B --> C["Extracted Page Documents"]
    C --> D["Recursive Character Text Splitter"]
    D --> E["Text Chunks + Metadata"]
    E --> F["Hugging Face Embedding Model"]
    F --> G[("ChromaDB Persistent Vector Store")]
```

### Question Answering Flow

```mermaid
flowchart TD
    A["User Question"] --> B["MMR Retriever"]
    C[("ChromaDB Vector Store")] --> B
    B --> D["Top Relevant Chunks"]
    D --> E["Context + Question Prompt"]
    A --> E
    E --> F["Groq LLM · GPT-OSS-20B"]
    F --> G["Context-Grounded Answer"]
    D --> H["Source Filename + Page Metadata"]
    G --> I["Streamlit Chat UI"]
    H --> I
```

### Frontend and Backend Responsibilities

| Layer | Responsibilities |
|---|---|
| Streamlit frontend (`app.py`) | PDF upload, library view, chat interface, session chat history, answer display, and source references. |
| RAG/application layer | Document loading, chunking, retriever configuration, prompt construction, and LLM invocation. |
| Embedding layer | Local sentence-transformer model converts document text into vectors. |
| Vector database | ChromaDB persists embeddings, text chunks, and metadata under `chroma_db/`. |
| LLM service | Groq API hosts the configured GPT-OSS-20B model for answer generation. |

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive frontend and dashboard |
| LangChain | LLM orchestration and RAG pipeline |
| Groq API | Hosted LLM inference |
| `openai/gpt-oss-20b` | Language model used for question answering |
| Hugging Face | Embedding model integration |
| Sentence Transformers | Semantic vector embeddings |
| `all-MiniLM-L6-v2` | Text embedding model |
| ChromaDB | Persistent vector database |
| PyPDFLoader | PDF loading and text extraction |
| RecursiveCharacterTextSplitter | Document chunking |
| MMR | Diverse and relevant document retrieval |
| python-dotenv | Environment variable management |

### Model and Retrieval Configuration

| Component | Configuration |
|---|---|
| LLM Provider | Groq |
| LLM Model | `openai/gpt-oss-20b` |
| Embedding Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Database | ChromaDB |
| Database Directory | `chroma_db/` |
| Chunk Size | 1000 characters |
| Chunk Overlap | 200 characters |
| Retrieval Strategy | Maximum Marginal Relevance |
| Retrieved Documents (`k`) | 4 |
| Candidate Documents (`fetch_k`) | 10 |
| MMR Diversity Parameter (`lambda_mult`) | 0.5 |

---

## 📂 Project Structure

```text
AI-Book-Assistent/
│
├── DocumentLoader/
│   ├── GRU.pdf
│   ├── deeplearning.pdf
│   ├── notes.txt
│   ├── pdfloader.py
│   ├── textloader.py
│   └── webpage.py
│
├── Retrivers/
│   ├── arixv.py
│   └── mmr.py
│
├── Vector Store/
│   └── DB.py
│
├── chroma_db/
│   └── Persistent ChromaDB storage
│
├── app.py
├── main.py
├── create_database.py
├── test.py
├── requirement.txt
├── .gitignore
└── README.md
```

### Module Responsibilities

| File | Responsibility |
|---|---|
| `app.py` | Streamlit application, PDF uploads, document library, chat interface, RAG question answering, and source references. |
| `main.py` | Command-line implementation of the RAG question-answering workflow. |
| `create_database.py` | Loads the initial Deep Learning PDF, splits its content, generates embeddings, and creates the ChromaDB database. |
| `test.py` | Manual test of PDF loading, chunking, and Groq-based LLM invocation. |
| `DocumentLoader/pdfloader.py` | Demonstrates loading PDF documents with PyPDFLoader. |
| `DocumentLoader/textloader.py` | Demonstrates loading text files with TextLoader. |
| `DocumentLoader/webpage.py` | Demonstrates extracting webpage content using WebBaseLoader. |
| `Retrivers/arixv.py` | Demonstrates retrieving research papers from arXiv. |
| `Retrivers/mmr.py` | Demonstrates similarity search and MMR retrieval using sample documents. |
| `Vector Store/DB.py` | Demonstrates creating a ChromaDB vector store and retrieving documents. |

**Note:** The additional loaders and retriever modules are standalone experiments. They are not currently integrated into the main Streamlit application.

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.11 or 3.12
- Git
- pip package manager
- Groq API key
- Internet connection for API access and initial model downloads

### 1. Clone the Repository

```bash
git clone https://github.com/Aryan-Ghasoliya/AI-Book-Assistent.git
cd AI-Book-Assistent
```

### 2. Create a Virtual Environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

The dependency file in this repository is named `requirement.txt`.

```bash
python -m pip install --upgrade pip
pip install -r requirement.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Get an API key from [Groq Console](https://console.groq.com/).

**Important:** Never upload your actual API key or `.env` file to GitHub.

### 5. Run the Application

```bash
streamlit run app.py
```

The application will generally be available at:

```text
http://localhost:8501
```

---

## 💬 How to Use the Application

1. Launch the application using Streamlit.
2. Open the sidebar and navigate to **Upload New Documents**.
3. Select one or more PDF books or documents.
4. Click **Add Documents to Library**.
5. Wait for text extraction, chunking, embedding generation, and database insertion.
6. Open the **Chat with Documents** tab.
7. Enter a question related to your uploaded documents.
8. Receive an AI-generated answer based on retrieved document context.
9. Expand the source references to view the associated document and page numbers.
10. Explore indexed documents and chunk counts in **My Library**.

### Example Questions

- What is the difference between CNN and RNN?
- Explain backpropagation in neural networks.
- What is gradient descent?
- How does an activation function work?
- Explain the working of a convolutional neural network.

Answers depend on the information available in the uploaded documents and the chunks retrieved for the question.

---

## 🔍 Understanding the RAG Implementation

### 1. Document Chunking

The project uses `RecursiveCharacterTextSplitter`:

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
```

Chunking makes large documents easier to retrieve from. Overlap helps preserve context between adjacent text segments.

### 2. Embedding Generation

The project uses `sentence-transformers/all-MiniLM-L6-v2` to convert text into numerical vector representations. These vectors support semantic retrieval rather than relying only on exact keyword matching.

### 3. Vector Database

ChromaDB stores document embeddings and associated metadata in the persistent `chroma_db/` directory. The indexed documents remain available across application sessions as long as the local database is preserved.

### 4. Maximum Marginal Relevance (MMR)

```python
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)
```

- `k=4`: Returns four selected chunks.
- `fetch_k=10`: Considers ten candidate chunks.
- `lambda_mult=0.5`: Balances relevance against diversity.

MMR helps reduce repetitive context when several similar chunks are retrieved.

### 5. LLM Integration

The application uses LangChain's `ChatGroq` integration with the `openai/gpt-oss-20b` model and `temperature=0`. The prompt instructs the model to answer using the supplied document context and to clearly state when the answer cannot be found.

### 6. Source References

Retrieved documents contain metadata associated with the original PDF. The application uses the source filename and page metadata to display references alongside generated answers.

---

## 🖥️ Alternative: Command-Line Version

The repository also contains a command-line implementation.

To create the initial database from the included Deep Learning PDF:

```bash
python create_database.py
```

Then start the CLI application:

```bash
python main.py
```

To exit the interactive session, enter:

```text
0
```

**Note:** `create_database.py` is an initial database-building script. The Streamlit application can also add new PDF documents to the persistent database directly.

---

## ⚠️ Current Limitations

- The main Streamlit interface currently supports PDF uploads only.
- TXT, webpage, and arXiv loaders are standalone demonstrations, not integrated into the main UI.
- Answers depend on PDF extraction quality and retrieval relevance.
- The system may not retrieve every relevant passage for a question.
- Groq API access is required for LLM-based question answering.
- The vector database is stored locally.
- There is no dedicated document deletion interface.
- Chat history is maintained in the Streamlit session and is not implemented as permanent conversation storage.
- The current implementation does not include user authentication or separate user-specific knowledge bases.
- The CLI implementation expects an existing compatible ChromaDB database.

---

## 🔐 Data and Security Considerations

- Store API keys in `.env` and never hardcode credentials.
- Do not commit private documents or confidential business data.
- Treat uploaded documents and the local vector database as potentially sensitive.
- Preserve the embedding model configuration when reopening an existing vector database.
- Avoid exposing the local ChromaDB directory publicly.

The repository currently contains sample PDFs and a committed `chroma_db/` directory. For production use, consider excluding generated vector database files and private source documents from version control, and rebuilding the database from approved documents when needed.

---

## 🔮 Future Improvements

- Support DOCX, TXT, and additional document formats in the main application.
- Document-level deletion and management.
- Conversation memory for multi-turn question answering.
- Hybrid search combining semantic and keyword retrieval.
- More detailed source citations and retrieved text previews.
- Retrieval evaluation and answer-quality metrics.
- User authentication and personalized document libraries.
- Multiple knowledge bases for different books or projects.
- PDF export of generated answers and summaries.
- Deployment using Streamlit Community Cloud or another hosting platform.

---

## 🎯 Learning Outcomes

This project demonstrates practical implementation and understanding of:

- Retrieval-Augmented Generation (RAG).
- Large Language Model integration.
- Semantic search and vector embeddings.
- Document ingestion and preprocessing.
- Text chunking and metadata management.
- Vector database management using ChromaDB.
- Similarity search and Maximum Marginal Relevance.
- Context-grounded question answering.
- LangChain components and orchestration.
- Building interactive AI applications with Streamlit.
- API credential management using environment variables.

---

## 👨‍💻 Author

**Aryan Ghasoliya**

- GitHub: [@Aryan-Ghasoliya](https://github.com/Aryan-Ghasoliya)
- Project Repository: [AI-Book-Assistent](https://github.com/Aryan-Ghasoliya/AI-Book-Assistent)

---

## 📄 License

No license file was identified in the repository during this review. Unless a license is added, the project should not be assumed to be open source under a particular license.

---

*Documentation prepared based on the repository's current source code and dependency file.*