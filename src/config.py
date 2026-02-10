"""
Configuration module for Agentic RAG system.
Loads settings from environment variables with support for multiple API keys.
"""
import os
from typing import List
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# API Keys - Support multiple keys for rotation
def get_api_keys() -> List[str]:
    """Get all available API keys from environment."""
    keys = []

    # Try to load numbered keys (KEY_1, KEY_2, KEY_3)
    for i in range(1, 10):  # Support up to 9 keys
        key = os.getenv(f"GOOGLE_API_KEY_{i}")
        if key:
            keys.append(key)

    # If no numbered keys found, use single key
    if not keys:
        single_key = os.getenv("GOOGLE_API_KEY")
        if single_key:
            keys.append(single_key)

    return keys

GOOGLE_API_KEYS = get_api_keys()
GOOGLE_API_KEY = GOOGLE_API_KEYS[0] if GOOGLE_API_KEYS else None  # Default/primary key

# Qdrant Configuration
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "rag_documents")

# Ollama Configuration
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")

# LLM Configuration
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-1.5-flash")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))

# Chunking Configuration
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# Retrieval Configuration
TOP_K = int(os.getenv("TOP_K", "3"))

# Paths
DATA_DIR = "data/pdfs"
TESTS_DIR = "tests"
QA_PAIRS_FILE = os.path.join(TESTS_DIR, "qa_pairs.csv")


def validate_config():
    """Validate that all required configuration is present."""
    errors = []

    if not GOOGLE_API_KEYS:
        errors.append("No GOOGLE_API_KEY found in .env file")

    if errors:
        raise ValueError(f"Configuration errors:\n" + "\n".join(f"  - {e}" for e in errors))

    print("✅ Configuration validated")
    print(f"   API Keys: {len(GOOGLE_API_KEYS)} key(s) loaded")
    if len(GOOGLE_API_KEYS) > 1:
        print(f"   🔑 Key rotation enabled ({len(GOOGLE_API_KEYS)} keys)")
    print(f"   Qdrant: {QDRANT_HOST}:{QDRANT_PORT}")
    print(f"   Collection: {COLLECTION_NAME}")
    print(f"   Embedding: {EMBEDDING_MODEL}")
    print(f"   LLM: {LLM_MODEL} (temp={TEMPERATURE})")
    print(f"   Chunks: {CHUNK_SIZE} chars (overlap={CHUNK_OVERLAP})")
    print(f"   Top-K: {TOP_K}")


if __name__ == "__main__":
    validate_config()