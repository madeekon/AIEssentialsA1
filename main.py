"""
Main orchestration script for Agentic RAG system.
"""
import argparse
from src.config import validate_config, GOOGLE_API_KEYS
from src.chunking import PDFProcessor, TextChunker
from src.vectorstore import VectorStore
from src.agent import RAGAgent
from src.evaluation import RAGEvaluator


def ingest_documents():
    """Ingest PDF documents into vector store."""
    print("\n" + "=" * 70)
    print("DOCUMENT INGESTION")
    print("=" * 70 + "\n")

    processor = PDFProcessor()
    pdfs = processor.load_all_pdfs()

    chunker = TextChunker()
    documents = chunker.process_all_pdfs(pdfs)

    vector_store = VectorStore()
    vector_store.add_documents(documents)

    print("\n✅ Ingestion complete!")
    print(f"   {len(documents)} chunks stored in Qdrant")


def chat_interactive():
    """Interactive chat with the agent."""
    print("\n" + "=" * 70)
    print("INTERACTIVE CHAT MODE")
    print("=" * 70)
    print("The agent will decide when to use retrieval.")
    print("Type 'exit' or 'quit' to stop.\n")

    agent = RAGAgent()

    if not agent.vector_store.collection_exists():
        print("❌ No documents found in vector store!")
        print("   Run ingestion first: python main.py --ingest")
        return

    while True:
        try:
            query = input("\n🧑 You: ").strip()

            if query.lower() in ['exit', 'quit', 'q']:
                print("👋 Goodbye!")
                break

            if not query:
                continue

            result = agent.chat(query, verbose=True)

        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


def run_evaluation(max_questions=None):
    """Run evaluation on Q&A pairs with automatic API key rotation."""
    # Use API keys from config (loaded from .env)
    api_keys = GOOGLE_API_KEYS if len(GOOGLE_API_KEYS) > 1 else None

    evaluator = RAGEvaluator(api_keys=api_keys)
    results = evaluator.evaluate(max_questions=max_questions, verbose=True, delay=15.0)

    evaluator.save_results(results, filename="evaluation_results.csv")

    metrics = results['metrics']
    print(f"\n📊 Final Metrics:")
    print(f"   Accuracy: {metrics['accuracy']:.2%}")
    print(f"   Retrieval Usage: {metrics['retrieval_rate']:.2%}")


def main():
    parser = argparse.ArgumentParser(description="Agentic RAG System")
    parser.add_argument('--ingest', action='store_true', help='Ingest PDF documents')
    parser.add_argument('--chat', action='store_true', help='Interactive chat mode')
    parser.add_argument('--evaluate', action='store_true', help='Run evaluation')
    parser.add_argument('--n', type=int, default=None, help='Number of questions for evaluation')

    args = parser.parse_args()

    # Validate configuration
    try:
        validate_config()
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return

    print()

    # Execute command
    if args.ingest:
        ingest_documents()

    elif args.chat:
        chat_interactive()

    elif args.evaluate:
        run_evaluation(max_questions=args.n)

    else:
        parser.print_help()
        print("\nExamples:")
        print("  python main.py --ingest          # Ingest documents")
        print("  python main.py --chat            # Chat with agent")
        print("  python main.py --evaluate        # Evaluate on all 60 questions")
        print("  python main.py --evaluate --n 5  # Evaluate on first 5 questions")


if __name__ == "__main__":
    main()