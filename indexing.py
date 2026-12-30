from langchain_community.document_loaders import PyPDFLoader

# Document Loading
loader = PyPDFLoader("data/textbook.pdf")

documents = loader.load()

