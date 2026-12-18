from langchain_community.document_loaders import TextLoader

data = TextLoader("DocumentLoader/notes.txt")

docs = data.load()

print(docs[0])