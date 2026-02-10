"""
Vector store module using Qdrant.
Handles document storage and retrieval.
"""
from typing import List, Dict
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from src.config import QDRANT_HOST, QDRANT_PORT, COLLECTION_NAME, TOP_K
from src.embedder import OllamaEmbedder
from src.chunking import Document


class VectorStore:
    """Qdrant vector store for RAG documents."""

    def __init__(self, collection_name: str = COLLECTION_NAME):
        self.collection_name = collection_name
        self.client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        self.embedder = OllamaEmbedder()

        print(f"✅ Connected to Qdrant at {QDRANT_HOST}:{QDRANT_PORT}")

    def create_collection(self, vector_size: int):
        """Create a new collection."""
        try:
            self.client.recreate_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE
                )
            )
            print(f"✅ Collection '{self.collection_name}' created (dim={vector_size})")
        except Exception as e:
            raise RuntimeError(f"Failed to create collection: {e}")

    def add_documents(self, documents: List[Document], batch_size: int = 100):
        """Add documents to the collection in batches."""
        print(f"\nAdding {len(documents)} documents to Qdrant...")
        print("=" * 50)

        # Get vector dimension
        vector_size = self.embedder.get_dimension()

        # Create collection
        self.create_collection(vector_size)

        # Prepare texts
        texts = [doc.text for doc in documents]

        # Generate embeddings
        print("Generating embeddings...")
        embeddings = self.embedder.embed_texts(texts)

        # Upload in batches to avoid timeout
        print(f"Uploading to Qdrant in batches of {batch_size}...")
        total_uploaded = 0

        for batch_start in range(0, len(documents), batch_size):
            batch_end = min(batch_start + batch_size, len(documents))

            # Prepare batch points
            batch_points = []
            for idx in range(batch_start, batch_end):
                doc = documents[idx]
                embedding = embeddings[idx]

                point = PointStruct(
                    id=idx,
                    vector=embedding,
                    payload={
                        'text': doc.text,
                        'source': doc.metadata['source'],
                        'page': doc.metadata['page'],
                        'chunk_id': doc.metadata['chunk_id']
                    }
                )
                batch_points.append(point)

            # Upload batch
            try:
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=batch_points
                )
                total_uploaded += len(batch_points)
                print(f"  Uploaded {total_uploaded}/{len(documents)} documents...", end='\r')
            except Exception as e:
                print(f"\n  ⚠️  Batch {batch_start}-{batch_end} failed: {e}")
                raise

        print()
        print("=" * 50)
        print(f"✅ Added {len(documents)} documents to Qdrant")

    def search(self, query: str, top_k: int = TOP_K) -> List[Dict]:
        """Search for relevant documents."""
        # Embed query
        query_vector = self.embedder.embed_text(query)

        # Search in Qdrant
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=top_k
        )

        # Format results
        documents = []
        for result in results:
            documents.append({
                'text': result.payload['text'],
                'source': result.payload['source'],
                'page': result.payload['page'],
                'score': result.score
            })

        return documents

    def collection_exists(self) -> bool:
        """Check if collection exists."""
        try:
            collections = self.client.get_collections()
            return any(c.name == self.collection_name for c in collections.collections)
        except:
            return False

    def get_collection_info(self) -> Dict:
        """Get collection information."""
        if not self.collection_exists():
            return {'exists': False}

        info = self.client.get_collection(self.collection_name)
        return {
            'exists': True,
            'vectors_count': info.vectors_count,
            'points_count': info.points_count
        }


if __name__ == "__main__":
    # Test connection
    vs = VectorStore()
    info = vs.get_collection_info()
    print(f"Collection info: {info}")