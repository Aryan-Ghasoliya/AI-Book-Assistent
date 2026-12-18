from langchain_community.document_loaders import WebBaseLoader

URL = "https://www.apple.com/in/newsroom/2025/10/apple-unleashes-m5-the-next-big-leap-in-ai-performance-for-apple-silicon/"

data = WebBaseLoader(URL)

docs = data.load()

print(docs[0].page_content)