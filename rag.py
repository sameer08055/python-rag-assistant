import os
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import bs4

# ── LangSmith tracing ──────────────────────────────────────
def setup_tracing(langsmith_api_key):
    os.environ['LANGCHAIN_TRACING_V2'] = 'true'
    os.environ['LANGCHAIN_ENDPOINT'] = 'https://api.smith.langchain.com'
    os.environ['LANGCHAIN_API_KEY'] = langsmith_api_key
    os.environ['LANGCHAIN_PROJECT'] = 'python-rag-assistant'

# ── Load and index documents ───────────────────────────────
def build_vectorstore():
    print("Loading documents...")
    
    # load multiple Python docs pages
    urls = [
        "https://docs.python.org/3/tutorial/introduction.html",
        "https://docs.python.org/3/tutorial/controlflow.html",
        "https://docs.python.org/3/tutorial/datastructures.html",
        "https://docs.python.org/3/tutorial/modules.html",
        "https://docs.python.org/3/tutorial/errors.html",
    ]
    
    loader = WebBaseLoader(
        web_paths=urls,
        bs_kwargs=dict(
            parse_only=bs4.SoupStrainer(
                class_=("body", "section")
            )
        )
    )
    docs = loader.load()
    print(f"Loaded {len(docs)} documents")
    
    # split
    print("Splitting documents...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    splits = splitter.split_documents(docs)
    print(f"Created {len(splits)} chunks")
    
    # embed and store
    print("Embedding and storing...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(splits, embeddings)
    vectorstore.save_local("faiss_index")
    print("Vectorstore saved!")
    
    return vectorstore

def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )
    return vectorstore

# ── Build RAG chain ────────────────────────────────────────
def build_rag_chain(groq_api_key, retrieval_type="similarity"):
    
    # load vectorstore
    import os
    if os.path.exists("faiss_index"):
        vectorstore = load_vectorstore()
    else:
        vectorstore = build_vectorstore()
    
    # setup retriever based on type
    if retrieval_type == "similarity":
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}
        )
    elif retrieval_type == "mmr":
        retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 3, "fetch_k": 10}
        )
    elif retrieval_type == "multiquery":
        from langchain_community.retrievers.multi_query import MultiQueryRetriever
        llm = ChatGroq(
            model_name="llama-3.1-8b-instant",
            groq_api_key=groq_api_key
        )
        retriever = MultiQueryRetriever.from_llm(
            retriever=vectorstore.as_retriever(),
            llm=llm
        )
    
    # setup LLM
    llm = ChatGroq(
        model_name="llama-3.1-8b-instant",
        groq_api_key=groq_api_key
    )
    
    # setup prompt
    template = ChatPromptTemplate.from_template("""
You are a helpful Python documentation assistant.
Use the following context to answer the question.
If you don't know the answer from the context, say so clearly.
Keep answers clear and beginner friendly.
If relevant, include short code examples.

Context:
{context}

Question:
{question}

Answer:""")
    
    # format docs helper
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    # build chain
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | template
        | llm
        | StrOutputParser()
    )
    
    return rag_chain, retriever

# ── Get retrieved chunks (for display) ────────────────────
def get_retrieved_chunks(question, retriever):
    docs = retriever.invoke(question)
    return [
        {
            "content": doc.page_content[:300],
            "source": doc.metadata.get("source", "unknown")
        }
        for doc in docs
    ]