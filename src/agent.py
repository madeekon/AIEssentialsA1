"""
Agentic RAG system using Google Gemini (NEW API) with function calling.
The agent decides when to use the retrieval tool.
"""
from google import genai
from google.genai.types import Tool, FunctionDeclaration, GenerateContentConfig
from typing import List, Dict
from src.config import GOOGLE_API_KEY, LLM_MODEL, TEMPERATURE
from src.vectorstore import VectorStore


class RAGAgent:
    """Intelligent agent that decides when to use RAG retrieval."""

    def __init__(self, api_key: str = None):
        # Use provided key or fall back to config
        key_to_use = api_key if api_key else GOOGLE_API_KEY
        self.client = genai.Client(api_key=key_to_use)

        self.vector_store = VectorStore()

        # Define the retrieval tool
        retrieve_documents = FunctionDeclaration(
            name="retrieve_documents",
            description=(
                "Searches the knowledge base containing 20 research papers about RAG systems, LLMs, and AI applications. "
                "**ALWAYS use this tool for ANY question that could be answered from academic research papers.** "
                "\n\n"
                "Use this tool when the question mentions:\n"
                "- Specific paper names, techniques, or frameworks (RAG, TreeQA, GraphRAG, HyDE, OG-RAG, RQ-RAG, CottonBot, etc.)\n"
                "- Technical implementation details or architectures\n"
                "- Experimental results, performance metrics, or evaluations\n"
                "- Domain applications (medical chatbots, agriculture, finance, legal, education)\n"
                "- LLM evaluation methods, bias analysis, or safety\n"
                "- Retrieval techniques, embeddings, vector databases\n"
                "- Transformers, attention mechanisms, or neural architectures\n"
                "- Specific researchers or institutions\n"
                "- Comparisons between different methods\n"
                "- 'How does X work?', 'What is X?', 'Explain X' (where X is technical)\n"
                "\n\n"
                "**When in doubt, USE THIS TOOL.** It's better to retrieve and find nothing than to guess.\n"
                "\n\n"
                "ONLY skip this tool for:\n"
                "- Pure greetings ('hi', 'hello', 'how are you')\n"
                "- Basic arithmetic (2+2)\n"
                "- Questions clearly outside the domain (sports, weather, celebrities)\n"
            ),
            parameters={
                "type": "OBJECT",
                "properties": {
                    "query": {
                        "type": "STRING",
                        "description": "The search query to find relevant documents"
                    }
                },
                "required": ["query"]
            }
        )

        self.tool = Tool(function_declarations=[retrieve_documents])
        self.model_name = LLM_MODEL

        print(f"✅ RAG Agent initialized with {LLM_MODEL}")
        print(f"   Tool available: retrieve_documents")

    def _execute_retrieval(self, query: str) -> str:
        """Execute the retrieval function with improved strategy."""
        print(f"   🔍 Agent calling retrieval tool with query: '{query}'")

        # Search vector store with higher top-k for better coverage
        results = self.vector_store.search(query, top_k=5)  # Increased from 3 to 5

        if not results:
            print(f"   ⚠️  No documents found!")
            return "No relevant documents found in the knowledge base."

        # Format context with clear separation
        context_parts = []
        for i, doc in enumerate(results, 1):
            context_parts.append(
                f"--- Document {i} ---\n"
                f"Source: {doc['source']} (Page {doc['page']}, Relevance: {doc['score']:.3f})\n"
                f"{doc['text']}\n"
            )

        context = "\n".join(context_parts)

        scores = [f"{d['score']:.3f}" for d in results]
        print(f"   ✅ Retrieved {len(results)} documents (scores: {scores})")
        
        return context

    def chat(self, query: str, verbose: bool = True) -> Dict:
        """Chat with the agent."""
        if verbose:
            print(f"\n{'=' * 60}")
            print(f"Query: {query}")
            print(f"{'=' * 60}")

        used_retrieval = False
        sources = []

        # Add system instruction to encourage retrieval
        system_instruction = (
            "You are a helpful RAG assistant with access to 20 research papers. "
            "When users ask about technical topics, research, or academic content, "
            "you should ALWAYS use the retrieve_documents tool first before answering. "
            "Only answer directly without retrieval for simple greetings or clearly out-of-domain questions."
        )

        try:
            chat = self.client.chats.create(
                model=self.model_name,
                config=GenerateContentConfig(
                    tools=[self.tool],
                    temperature=TEMPERATURE,
                    system_instruction=system_instruction  # Add this
                )
            )

            # Send initial message
            response = chat.send_message(query)

            # Check for function calls
            while response.candidates[0].content.parts:
                part = response.candidates[0].content.parts[0]

                # Check if there's a function call
                if hasattr(part, 'function_call') and part.function_call:
                    func_call = part.function_call

                    if func_call.name == "retrieve_documents":
                        used_retrieval = True

                        # Extract query argument
                        retrieval_query = func_call.args.get('query', query)

                        # Execute retrieval
                        context = self._execute_retrieval(retrieval_query)

                        # Send function response back
                        response = chat.send_message({
                            "parts": [{
                                "functionResponse": {
                                    "name": "retrieve_documents",
                                    "response": {
                                        "content": context
                                    }
                                }
                            }]
                        })
                    else:
                        break
                else:
                    # No function call, we have the answer
                    break

            # Extract final answer
            answer = response.text

        except Exception as e:
            if verbose:
                print(f"❌ Error: {e}")
            return {
                'answer': f"Error: {str(e)}",
                'used_retrieval': used_retrieval,
                'sources': sources
            }

        if verbose:
            print(f"\n{'='*60}")
            print(f"Used Retrieval: {'✅ YES' if used_retrieval else '❌ NO'}")
            print(f"{'='*60}")
            print(f"Answer:\n{answer}")
            print(f"{'='*60}\n")

        return {
            'answer': answer,
            'used_retrieval': used_retrieval,
            'sources': sources
        }


def test_agent():
    """Test the agent with different types of questions."""
    agent = RAGAgent()

    # Check if collection exists
    if not agent.vector_store.collection_exists():
        print("❌ No documents in vector store!")
        print("   Run ingestion first: python main.py --ingest")
        return

    print("\n" + "="*60)
    print("TESTING AGENTIC RAG SYSTEM")
    print("="*60)

    # Test queries
    test_queries = [
        # Should use retrieval (document-specific)
        "What is TreeQA and what problem does it solve?",

        # Should NOT use retrieval (general knowledge)
        "What is 2 + 2?",

        # Should use retrieval (technical)
        "How does GraphRAG extract entities from text?",

        # Should NOT use retrieval (greeting)
        "Hello, how are you?"
    ]

    for query in test_queries:
        result = agent.chat(query, verbose=True)
        input("Press Enter to continue...")


if __name__ == "__main__":
    test_agent()