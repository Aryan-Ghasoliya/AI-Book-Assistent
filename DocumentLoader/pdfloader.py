from langchain_community.document_loaders import PyPDFLoader

data = PyPDFLoader("DocumentLoader/GRU.pdf")

docs = data.load()

print(len(docs))