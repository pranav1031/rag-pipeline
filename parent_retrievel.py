from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_classic.storage import InMemoryStore


# 1. Load PDF
loader = PyPDFLoader(
    "data/selene_base_operations_handbook_rag.pdf"
)
documents = loader.load()

print("Total pages:", len(documents))

# 2. Create parent and child splitters
parent_splitter = RecursiveCharacterTextSplitter(
  chunk_size=2000,
  chunk_overlap=200
)

child_splitter = RecursiveCharacterTextSplitter(
  chunk_size=400,
  chunk_overlap=50
)

# 3. Create embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# 4. Create Chroma vector store
vector_store = Chroma(
    collection_name="selene_parent_child",
    persist_directory="./parent_chroma_db",
    embedding_function=embeddings
)


# 5. Create parent document store
store = InMemoryStore()

# 6. Create Parent Document Retriever
retriever = ParentDocumentRetriever(
    vectorstore=vector_store,
    docstore=store,
    parent_splitter=parent_splitter,
    child_splitter=child_splitter,
    search_kwargs={"k": 3}
)


# 7. Index documents
retriever.add_documents(documents)


# 8. Test retrieval
query = "What changes were made to prevent excessive moisture in the greenhouses?"

results = retriever.invoke(query)

for i, doc in enumerate(results):
    print(f"\nParent Result {i+1}")
    print("Page:", doc.metadata.get("page"))
    print("Characters:", len(doc.page_content))
    print(doc.page_content)
