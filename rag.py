from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
  model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma(
  collection_name="textbook_collection",
  persist_directory="./chroma_db",
  embedding_function=embeddings
)

retriever = vector_store.as_retriever(
  search_type="similarity",
  search_kwargs={"k": 3}
)

query = "Who was director during the wheat blight?"

relevant_docs = retriever.invoke(query)

for doc in relevant_docs:
  print(doc.page_content)
  print(doc.metadata)
  print("----------------")