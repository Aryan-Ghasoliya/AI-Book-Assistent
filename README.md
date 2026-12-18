📚 AI Book Assistant — Chat with Your Books Using RAG

An AI-powered document question-answering application that allows users to upload PDF books, build a searchable knowledge base, and interact with their documents using natural language.

Built using Retrieval-Augmented Generation (RAG), LangChain, Groq, Hugging Face Embeddings, ChromaDB, and Streamlit.

The application retrieves relevant information from uploaded documents and uses an LLM to generate context-aware answers, helping users find information without manually searching through lengthy books.

🚀 Project Overview

Reading and searching through large books, research papers, and technical documents can be time-consuming.

The AI Book Assistant solves this problem by combining semantic search with Large Language Models (LLMs).

Users can upload PDF documents, ask questions in natural language, and receive answers based on the information contained in their documents.

Instead of relying entirely on the LLM's pre-trained knowledge, the system retrieves relevant document chunks from a vector database and provides them as context to the model.

This project demonstrates the practical implementation of a Retrieval-Augmented Generation (RAG) pipeline.

✨ Key Features
PDF Document Upload: Upload multiple PDF files through an interactive Streamlit interface.
Intelligent Document Processing: Extract text from PDF documents and divide it into smaller chunks.
Semantic Search: Convert text into vector embeddings for meaning-based retrieval.
Vector Database: Store and retrieve document embeddings using ChromaDB.
RAG-Based Question Answering: Generate answers using retrieved document context.
MMR Retrieval: Use Maximum Marginal Relevance to retrieve relevant and diverse document chunks.
Source References: Display the source document and page number associated with retrieved information.
Persistent Knowledge Base: Store document embeddings locally so they remain available across application sessions.
Interactive Chat Interface: Ask follow-up questions through a conversational Streamlit interface.
Document Library: View uploaded documents and their corresponding text chunk counts.
🛠️ Technology Stack
Technology	Purpose
Python	Core programming language
LangChain	RAG pipeline and LLM orchestration
Groq API	Large Language Model inference
GPT-OSS-20B	Language model
Hugging Face	Text embedding generation
Sentence Transformers	Semantic embeddings
all-MiniLM-L6-v2	Embedding model
ChromaDB	Vector database
Streamlit	Interactive frontend
PyPDF	PDF document loading
RecursiveCharacterTextSplitter	Document chunking
Python Dotenv	Environment variable management
🧠 System Architecture

The application follows a Retrieval-Augmented Generation architecture.

1. Document Ingestion Pipeline
The user uploads one or more PDF documents.
PyPDFLoader extracts text and metadata from the PDFs.
RecursiveCharacterTextSplitter divides the extracted content into smaller chunks.
Each chunk is converted into a numerical vector using the Hugging Face embedding model.
The generated embeddings are stored in ChromaDB.
2. Question Answering Pipeline
The user submits a question through the Streamlit chat interface.
The question is used to search the ChromaDB vector database.
The MMR retriever identifies relevant document chunks.
Retrieved chunks are combined into contextual information.
The context and user question are passed to the Groq-hosted LLM.
The LLM generates an answer using the provided document context.
The application displays the answer along with available source document and page references.
Architecture Diagram
mermaid
flowchart TD
    A[PDF Upload] --> B[PyPDFLoader]
    B --> C[Text Extraction]
    C --> D[Recursive Character Text Splitter]
    D --> E[Hugging Face Embeddings]
    E --> F[(ChromaDB Vector Store)]

    G[User Question] --> H[MMR Retriever]
    F --> H
    H --> I[Relevant Document Chunks]
    I --> J[Context + Prompt]
    J --> K[Groq LLM - GPT-OSS-20B]
    K --> L[Generated Answer]
    L --> M[Streamlit Chat Interface]
    I --> N[Source References]
    N --> M

📂 Project Structure
text
AI-Book-Assistent/
│
├── DocumentLoader/
│   └── deeplearning.pdf
│
├── Retrivers/
│
├── Vector Store/
│
├── chroma_db/
│   └── ChromaDB persistent storage
│
├── app.py
│   └── Streamlit application
│
├── main.py
│   └── Command-line RAG implementation
│
├── create_database.py
│   └── Document ingestion and database creation
│
├── requirement.txt
│   └── Project dependencies
│
├── test.py
│   └── Testing script
│
└── .gitignore

⚙️ Installation and Setup

Follow these steps to run the project locally.

Prerequisites
Python 3.11 or 3.12
pip package manager
Git
Groq API key
Step 1: Clone the Repository
bash
git clone https://github.com/Aryan-Ghasoliya/AI-Book-Assistent.git


Navigate into the project directory:

bash
cd AI-Book-Assistent

Step 2: Create a Virtual Environment
bash
python -m venv venv


Activate the environment.

Windows:

bash
venv\Scripts\activate


Linux / macOS:

bash
source venv/bin/activate

Step 3: Install Dependencies

The dependency file in this repository is named requirement.txt.

bash
pip install -r requirement.txt

Step 4: Configure Environment Variables

Create a .env file in the root directory.

Add your Groq API key:

env
GROQ_API_KEY=your_groq_api_key_here


You can obtain an API key from:

https://console.groq.com/keys

Important: Never upload your actual API key or .env file to GitHub.

Step 5: Run the Application

Launch the Streamlit application:

bash
streamlit run app.py


The application will open in your browser, generally at:

text
http://localhost:8501

💬 How to Use
Launch the application using Streamlit.
Open the sidebar and navigate to Upload New Documents.
Select one or more PDF books or documents.
Click Add Documents to Library.
Wait for the document processing and embedding generation to complete.
Navigate to the Chat with Documents tab.
Enter a question related to your uploaded documents.
Receive an AI-generated answer based on the retrieved document context.
Expand the source references to see the associated document and page information.

You can also explore your indexed documents in the My Library section.

🔍 RAG Implementation Details
Document Chunking

The project uses RecursiveCharacterTextSplitter to divide documents into manageable chunks.

Current configuration:

Parameter	Value
Chunk Size	1000
Chunk Overlap	200

Chunk overlap helps preserve contextual continuity between adjacent text segments.

Embedding Model

The project uses:

sentence-transformers/all-MiniLM-L6-v2

This model converts document chunks into dense vector representations, allowing semantic similarity-based retrieval.

Vector Database

ChromaDB is used to store document embeddings and associated metadata.

The database uses a local persistent directory:

text
chroma_db/

Retrieval Strategy

The application uses Maximum Marginal Relevance (MMR) retrieval.

Current configuration:

python
search_type="mmr"

search_kwargs={
    "k": 4,
    "fetch_k": 10,
    "lambda_mult": 0.5
}


MMR helps balance relevance and diversity when selecting document chunks, reducing the chance of retrieving highly similar content repeatedly.

LLM Integration

The project uses LangChain's ChatGroq integration with:

python
model="openai/gpt-oss-20b"


The prompt instructs the model to use only the retrieved document context and indicate when the answer cannot be found in the documents.

🖥️ Alternative: Command-Line Version

The repository also contains a command-line implementation of the RAG pipeline.

To run it:

bash
python main.py


This version allows users to interact with the existing ChromaDB knowledge base directly through the terminal.

To exit the interactive session, enter:

text
0

🎯 Learning Outcomes

This project helped demonstrate practical implementation and understanding of:

Retrieval-Augmented Generation (RAG).
Large Language Model (LLM) integration.
Semantic search and vector embeddings.
Document ingestion and preprocessing.
Vector database management using ChromaDB.
Context-aware question answering.
LangChain components and orchestration.
MMR-based information retrieval.
Building interactive AI applications with Streamlit.
Managing API credentials using environment variables.
🔮 Future Improvements

Potential enhancements for the project include:

Support for additional document formats such as DOCX and TXT.
Conversation memory for improved multi-turn interactions.
Hybrid search combining keyword-based and semantic retrieval.
Improved document management, including document deletion.
Better retrieval evaluation and answer-quality metrics.
User authentication and personalized document libraries.
Deployment using Streamlit Community Cloud or other hosting platforms.
More detailed source citations and document-level answer verification.
⚠️ Current Limitations
The current Streamlit interface primarily supports PDF uploads.
Answer quality depends on document extraction, retrieval relevance, and the selected LLM.
The application requires a valid Groq API key for LLM inference.
The vector database is stored locally, so the current implementation is designed primarily for local usage.
Answers are grounded in retrieved chunks and may not cover information that was not retrieved.
👨‍💻 Author

Aryan Ghasoliya

GitHub: @Aryan-Ghasoliya

Project Repository: AI-Book-Assistent

⭐ If you find this project interesting, consider giving the repository a star!

Built with Python, LangChain, RAG, and Generative AI.