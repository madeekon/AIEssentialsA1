# Agentic RAG System with Smart Retrieval

## Architecture

```
User Query
    ↓
Gemini Agent (with retrieval_tool)
    ↓
Agent Decision:
    ├─ "Need documents?" → YES → retrieve_documents()
    │                             ↓
    │                        Embed → Qdrant → Top-5 chunks
    │                             ↓
    │                        Answer with context
    │
    └─ "I know this!" → NO → Answer directly
```

## 📁 Project Structure

```
AIEssentialsA1/
├── data/pdfs/           # 20 PDF files
├── src/
│   ├── config.py        # Configuration
│   ├── embedder.py      # Ollama embeddings
│   ├── chunking.py      # PDF processing
│   ├── vectorstore.py   # Qdrant operations
    ├── __init__.py      
│   ├── agent.py         # AGENTIC SYSTEM
│   └── evaluation.py    # LLM-as-judge
├── tests/
│   └── qa_pairs.csv     # 60 Q&A pairs
├── main.py              # Main CLI
├── docker-compose.yml
├── requirements.txt
├── .gitignore
├── evaluation_results.csv
├── evaluation_results.xlsx
├── README.md
└── .env                 # API keys
```

## 🎓 How the Agent Works

The agent has access to a **retrieval tool** with this description:

```
Use this tool when the question asks about:
- Specific research papers (RAG, TreeQA, GraphRAG, etc.)
- Technical details from publications
- Domain-specific applications

DO NOT use for:
- General knowledge questions
- Greetings
- Basic math
```