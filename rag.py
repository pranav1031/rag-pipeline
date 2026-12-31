
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# 1. Load environment variables
load_dotenv()


# 2. Initialize the LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# 3. Initialize embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# 4. Load existing Chroma database
vector_store = Chroma(
    collection_name="textbook_collection",
    persist_directory="./chroma_db",
    embedding_function=embeddings
)


# 5. Create retriever
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)


# 6. Create prompt template
prompt = ChatPromptTemplate.from_template("""
You are a helpful AI assistant.

Answer using ONLY the provided context.

If the answer is not present in the context,
say that you don't know.

Context:
{context}

Question:
{question}

Answer:
""")


# 7. Create output parser
parser = StrOutputParser()


# 8. Create RAG chain
rag_chain = prompt | llm | parser


# 9. Ask questions
while True:

    query = input("\nAsk a question (or type exit): ")

    if query.lower() == "exit":
        break

    # Retrieve relevant documents
    relevant_docs = retriever.invoke(query)

    # Extract context
    context = "\n\n".join(
        doc.page_content for doc in relevant_docs
    )

    # Generate answer
    response = rag_chain.invoke({
        "context": context,
        "question": query
    })

    print("\nAnswer:", response)

    # Display source pages
    print("\nSources:")

    for doc in relevant_docs:
        print("Page:", doc.metadata.get("page", "Unknown"))
