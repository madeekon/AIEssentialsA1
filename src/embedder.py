"""
Embedder module using Ollama's nomic-embed-text model.
"""
import ollama
from typing import List
from src.config import OLLAMA_HOST, EMBEDDING_MODEL


class OllamaEmbedder:
    """Wrapper for Ollama embedding model."""

    def __init__(self, model: str = EMBEDDING_MODEL, host: str = OLLAMA_HOST):
        self.model = model
        self.host = host
        self._client = ollama.Client(host=host)
        self._validate_model()

    def _validate_model(self):
        """Check if the embedding model is available."""
        try:
            models = self._client.list()
            model_names = [m['name'] for m in models.get('models', [])]

            if not any(self.model in name for name in model_names):
                print(f"⚠️  Model '{self.model}' not found. Pulling...")
                self._client.pull(self.model)
                print(f"✅ Model '{self.model}' ready")
            else:
                print(f"✅ Embedding model ready: {self.model}")

        except Exception as e:
            raise RuntimeError(
                f"Failed to connect to Ollama at {self.host}\n"
                f"Make sure Ollama is running: ollama serve\n"
                f"Error: {str(e)}"
            )

    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        try:
            response = self._client.embeddings(
                model=self.model,
                prompt=text
            )
            return response['embedding']
        except Exception as e:
            raise RuntimeError(f"Embedding failed: {str(e)}")

    def embed_texts(self, texts: List[str], show_progress: bool = True) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        embeddings = []
        total = len(texts)

        for i, text in enumerate(texts, 1):
            if show_progress and (i % 10 == 0 or i == total):
                print(f"  Embedding {i}/{total}...", end='\r')

            embedding = self.embed_text(text)
            embeddings.append(embedding)

        if show_progress:
            print()  # New line
        return embeddings

    def get_dimension(self) -> int:
        """Get embedding dimension."""
        test_embedding = self.embed_text("test")
        return len(test_embedding)


if __name__ == "__main__":
    print("Testing Embedder...")
    embedder = OllamaEmbedder()

    text = "What is RAG?"
    embedding = embedder.embed_text(text)
    print(f"Text: '{text}'")
    print(f"Dimension: {len(embedding)}")
    print(f"Sample: {embedding[:5]}")