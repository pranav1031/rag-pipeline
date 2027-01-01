from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

loader = PyPDFLoader("data/textbook.pdf")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma(
    collection_name="textbook_collection",
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

vector_retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)

bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 3

ensemble_retriever = EnsembleRetriever(
  retrievers=[vector_retriever, bm25_retriever],
  weights=[0.5, 0.5]
)

query = "What changes were made to prevent excessive moisture in the greenhouses?"

# 1. Vector Search
print("\n========== VECTOR SEARCH ==========")

vector_results = vector_retriever.invoke(query)

for i, doc in enumerate(vector_results):
    print(f"\nResult {i+1}")
    print("Page:", doc.metadata.get("page"))
    print(doc.page_content[:300])


# 2. Keyword Search
print("\n========== BM25 SEARCH ==========")

bm25_results = bm25_retriever.invoke(query)

for i, doc in enumerate(bm25_results):
    print(f"\nResult {i+1}")
    print("Page:", doc.metadata.get("page"))
    print(doc.page_content[:300])


# 3. Hybrid Search
print("\n========== HYBRID SEARCH ==========")

hybrid_results = ensemble_retriever.invoke(query)

for i, doc in enumerate(hybrid_results):
    print(f"\nResult {i+1}")
    print("Page:", doc.metadata.get("page"))
    print(doc.page_content[:300])