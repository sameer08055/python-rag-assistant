# 🐍 Python Documentation RAG Assistant

A conversational AI assistant that answers questions about Python
using Retrieval Augmented Generation (RAG), built with LangChain,
FAISS, Groq, and Streamlit.

---

## Demo

> Ask questions like:
> - "What are Python lists?"
> - "How do for loops work?"
> - "What is exception handling?"
> - "How do I import modules?"

---

## Architecture

```
Python Docs (Web)
      ↓
WebBaseLoader → loads pages
      ↓
RecursiveCharacterTextSplitter → splits into chunks
      ↓
HuggingFace Embeddings → converts chunks to vectors
      ↓
FAISS Vectorstore → stores vectors locally
      ↓
User asks question
      ↓
Retriever → finds relevant chunks (similarity / MMR / multiquery)
      ↓
ChatGroq (Llama 3) → generates answer from context
      ↓
Streamlit → displays answer
```

---

## Tech Stack

| Tool | Purpose |
|---|---|
| LangChain | Chains, prompts, retrievers |
| FAISS | Local vector storage |
| HuggingFace | Free embeddings (all-MiniLM-L6-v2) |
| Groq | LLM inference (llama-3.1-8b-instant) |
| LangSmith | Tracing and monitoring |
| Streamlit | User interface |
| BeautifulSoup4 | Web scraping |

---

## Features

- **3 retrieval strategies** — similarity, MMR, multiquery
- **Show retrieved chunks** — see exactly what context informed the answer
- **Sample questions** — click to ask common questions instantly
- **LangSmith tracing** — full observability of every chain call
- **Local embeddings** — no OpenAI needed, runs on HuggingFace for free

---

## Setup

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/python-rag-assistant.git
cd python-rag-assistant
```

### 2. Create a virtual environment
```bash
python -m venv venv

# Mac/Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Get your API keys

**Groq API key (required):**
- Go to [console.groq.com](https://console.groq.com)
- Create a free account
- Generate an API key

**LangSmith API key (optional — for tracing):**
- Go to [smith.langchain.com](https://smith.langchain.com)
- Create a free account
- Generate an API key

### 5. Run the app
```bash
streamlit run app.py
```

### 6. Open in browser
```
http://localhost:8501
```

---

## Project Structure

```
python-rag-assistant/
    ├── app.py              # Streamlit interface
    ├── rag.py              # RAG pipeline logic
    ├── requirements.txt    # Dependencies
    ├── README.md           # This file
    └── .gitignore          # Files to ignore
```

---

## How it works

### 1. Indexing (first run only)
```
Load Python docs → Split into 1000 char chunks → 
Embed with HuggingFace → Store in FAISS → Save to disk
```

### 2. Retrieval
```
Question → Embed query → Search FAISS → Return top k chunks
```

### 3. Generation
```
Question + chunks → Prompt template → Groq LLM → Answer
```

---

## Retrieval Strategies

| Strategy | How it works | Best for |
|---|---|---|
| Similarity | Returns top k most similar chunks | Simple factual questions |
| MMR | Returns relevant AND diverse chunks | Broad questions |
| Multiquery | Generates multiple query versions | Vague questions |

---

## What I learned building this

- How RAG pipelines work end to end
- Different chunking strategies and their tradeoffs
- How embeddings capture semantic meaning
- Difference between similarity search and MMR retrieval
- How to trace LLM applications with LangSmith
- Building production ready Streamlit apps

---

## Future improvements

- [ ] Add chat memory between questions
- [ ] Add more Python documentation pages
- [ ] Add Plotly visualizations
- [ ] Support PDF uploads
- [ ] Add RAGAS evaluation
- [ ] Deploy to Streamlit Cloud

---

## License

MIT License — feel free to use and modify