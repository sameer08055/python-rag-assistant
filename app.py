import streamlit as st
import os
from rag import setup_tracing, build_rag_chain, build_vectorstore, get_retrieved_chunks

# ── Page config ────────────────────────────────────────────
st.set_page_config(
    page_title="Python Docs RAG Assistant",
    page_icon="🐍",
    layout="wide"
)

st.title("🐍 Python Documentation Assistant")
st.caption("Ask any question about Python — powered by RAG")

# ── Sidebar — API keys and settings ───────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    
    groq_api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_..."
    )
    
    langsmith_api_key = st.text_input(
        "LangSmith API Key (optional)",
        type="password",
        placeholder="lsv2_..."
    )
    
    retrieval_type = st.selectbox(
        "Retrieval Strategy",
        ["similarity", "mmr", "multiquery"],
        help="""
        similarity: basic similarity search
        mmr: diverse results
        multiquery: multiple query versions
        """
    )
    
    show_chunks = st.toggle("Show retrieved chunks", value=False)
    
    st.divider()
    
    # rebuild vectorstore button
    if st.button("🔄 Rebuild Vectorstore"):
        with st.spinner("Rebuilding vectorstore..."):
            build_vectorstore()
        st.success("Vectorstore rebuilt!")
    
    st.divider()
    st.markdown("**Sample questions:**")
    sample_questions = [
        "What are Python lists?",
        "How do for loops work?",
        "What is exception handling?",
        "How do I import modules?",
        "What are dictionaries?",
    ]
    for q in sample_questions:
        if st.button(q, use_container_width=True):
            st.session_state.sample_question = q

# ── Main chat interface ────────────────────────────────────

# initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
    st.session_state.retriever = None

# display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "chunks" in message and show_chunks:
            with st.expander("📄 Retrieved chunks"):
                for i, chunk in enumerate(message["chunks"]):
                    st.markdown(f"**Chunk {i+1}** — `{chunk['source']}`")
                    st.text(chunk["content"])
                    st.divider()

# handle sample question click
if "sample_question" in st.session_state:
    prompt = st.session_state.sample_question
    del st.session_state.sample_question
else:
    prompt = st.chat_input("Ask a Python question...")

# handle input
if prompt:
    if not groq_api_key:
        st.error("Please enter your Groq API key in the sidebar!")
        st.stop()
    
    # setup tracing if key provided
    if langsmith_api_key:
        setup_tracing(langsmith_api_key)
    
    # build chain if not already built or settings changed
    chain_key = f"{groq_api_key}_{retrieval_type}"
    if st.session_state.rag_chain is None or st.session_state.get("chain_key") != chain_key:
        with st.spinner("Setting up RAG pipeline..."):
            rag_chain, retriever = build_rag_chain(groq_api_key, retrieval_type)
            st.session_state.rag_chain = rag_chain
            st.session_state.retriever = retriever
            st.session_state.chain_key = chain_key
    
    # display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # add to history
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })
    
    # get retrieved chunks
    chunks = get_retrieved_chunks(prompt, st.session_state.retriever)
    
    # generate and stream answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = st.session_state.rag_chain.invoke(prompt)
        st.markdown(response)
        
        # show chunks if enabled
        if show_chunks:
            with st.expander("📄 Retrieved chunks"):
                for i, chunk in enumerate(chunks):
                    st.markdown(f"**Chunk {i+1}** — `{chunk['source']}`")
                    st.text(chunk["content"])
                    st.divider()
    
    # add to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "chunks": chunks
    })