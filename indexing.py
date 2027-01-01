from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Document Loading
loader = PyPDFLoader("data/selene_base_operations_handbook_rag.pdf")

documents = loader.load()

# Text Splitting

splitter = RecursiveCharacterTextSplitter(
  chunk_size=1000,
  chunk_overlap=200
)

chunks = splitter.split_documents(documents)

# Generate Embeddings and store in Chroma

embeddings = HuggingFaceEmbeddings(
  model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma.from_documents(
  documents=chunks,
  embedding=embeddings,
  persist_directory="./chroma_db",
  collection_name="textbook_collection"
)

print("Documents successfully stored")