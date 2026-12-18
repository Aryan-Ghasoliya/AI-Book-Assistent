from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

data = PyPDFLoader("DocumentLoader/deeplearning.pdf")
docs = data.load()

splitter = RecursiveCharacterTextSplitter(
          chunk_size = 1000,
          chunk_overlap = 200
)

chunks = splitter.split_documents(docs)

template = ChatPromptTemplate([
    ("system", "yor are an AI that sumerizes the text"),
    ("human","{data}")
])

llm = ChatGroq(
    model = "openai/gpt-oss-20b"
)

prompt = template.format_messages(data = docs)

result = llm.invoke(prompt)

print(result.content)   