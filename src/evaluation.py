"""
LLM-as-Judge evaluation module with API key rotation support.
"""
import pandas as pd
import time
from google import genai
from typing import Dict, List
from src.config import GOOGLE_API_KEY, LLM_MODEL, QA_PAIRS_FILE
from src.agent import RAGAgent


class LLMJudge:
    """LLM-as-judge with API key rotation support."""

    def __init__(self, api_keys: List[str] = None):
        # If multiple keys provided, use rotation; otherwise use single key
        if api_keys and len(api_keys) > 1:
            self.api_keys = api_keys
            self.use_rotation = True
            self.current_key_index = 0
            print(f"✅ LLM Judge initialized with {len(api_keys)} API keys (rotation enabled)")
        else:
            self.api_keys = [api_keys[0] if api_keys else GOOGLE_API_KEY]
            self.use_rotation = False
            print(f"✅ LLM Judge initialized with single API key")

        self.model_name = LLM_MODEL
        self._init_client()

    def _init_client(self):
        """Initialize client with current API key."""
        current_key = self.api_keys[self.current_key_index]
        self.client = genai.Client(api_key=current_key)

    def _rotate_key(self):
        """Rotate to next API key."""
        if self.use_rotation:
            self.current_key_index = (self.current_key_index + 1) % len(self.api_keys)
            self._init_client()
            print(f"   🔄 Switched to API key {self.current_key_index + 1}/{len(self.api_keys)}")

    def judge_answer(self, question: str, predicted_answer: str, true_answer: str) -> Dict:
        """Judge if predicted answer is semantically equivalent to true answer."""
        prompt = f"""You are an expert evaluator judging the semantic equivalence of two answers.

Question: {question}

Ground Truth Answer: {true_answer}

Predicted Answer: {predicted_answer}

Task: Determine if the Predicted Answer is semantically correct compared to the Ground Truth.
The answers don't need to be word-for-word identical, but they should convey the same key information and facts.

Respond ONLY with a JSON object in this format:
{{
    "correct": true or false,
    "explanation": "brief explanation of your judgment"
}}

Do not include any other text outside the JSON object."""

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt
            )

            response_text = response.text.strip()

            # Remove markdown code blocks if present
            if response_text.startswith("```"):
                response_text = response_text.split("```")[1]
                if response_text.startswith("json"):
                    response_text = response_text[4:]
                response_text = response_text.strip()

            # Parse JSON
            import json
            result = json.loads(response_text)

            return {
                'correct': result.get('correct', False),
                'explanation': result.get('explanation', '')
            }

        except Exception as e:
            print(f"   ⚠️  Judge error: {e}")
            return {
                'correct': False,
                'explanation': f"Evaluation error: {str(e)}"
            }


class RAGEvaluator:
    """Evaluates RAG system on Q&A pairs with API key rotation."""

    def __init__(self, api_keys: List[str] = None):
        # Initialize agent with first API key or default
        if api_keys:
            self.agent = RAGAgent(api_key=api_keys[0])
        else:
            self.agent = RAGAgent()

        # Initialize judge with all API keys for rotation
        self.judge = LLMJudge(api_keys=api_keys)
        self.qa_pairs = self._load_qa_pairs()

        self.api_keys = api_keys if api_keys else [GOOGLE_API_KEY]
        self.questions_per_key = 20  # Switch API key every 20 questions

        print(f"✅ Evaluator initialized")
        print(f"   Loaded {len(self.qa_pairs)} Q&A pairs")
        if len(self.api_keys) > 1:
            print(f"   Using {len(self.api_keys)} API keys ({self.questions_per_key} questions each)")

    def _load_qa_pairs(self) -> pd.DataFrame:
        """Load Q&A pairs from CSV."""
        try:
            df = pd.read_csv(QA_PAIRS_FILE)
            return df
        except Exception as e:
            raise FileNotFoundError(f"Failed to load Q&A pairs: {e}")

    def evaluate(self, max_questions: int = None, verbose: bool = True, delay: float = 15.0) -> Dict:
        """
        Evaluate RAG system with API key rotation.

        Args:
            max_questions: Limit number of questions (None = all)
            verbose: Print progress
            delay: Delay between questions in seconds (reduced from 15s)

        Returns:
            Dict with results and metrics
        """
        if not self.agent.vector_store.collection_exists():
            raise RuntimeError("Vector store is empty! Run ingestion first.")

        qa_subset = self.qa_pairs if max_questions is None else self.qa_pairs.head(max_questions)

        print(f"\n{'='*70}")
        print(f"EVALUATING RAG SYSTEM ON {len(qa_subset)} QUESTIONS")
        print(f"{'='*70}")
        print(f"⏱️  Delay between questions: {delay}s")
        print(f"⏱️  Estimated time: ~{len(qa_subset) * delay / 60:.1f} minutes")
        if len(self.api_keys) > 1:
            print(f"🔑 Using {len(self.api_keys)} API keys (rotating every {self.questions_per_key} questions)")
        print(f"{'='*70}\n")

        results = []
        correct_count = 0
        retrieval_used_count = 0

        for idx, row in qa_subset.iterrows():
            question_num = idx + 1  # 1-indexed for display

            # Rotate API key every 20 questions
            if len(self.api_keys) > 1 and question_num > 1 and (question_num - 1) % self.questions_per_key == 0:
                self.judge._rotate_key()
                # Also rotate agent's API key
                key_index = ((question_num - 1) // self.questions_per_key) % len(self.api_keys)
                self.agent = RAGAgent(api_key=self.api_keys[key_index])

            question_id = row['id']
            paper_id = row['paper']
            question = row['question']
            true_answer = row['answer']

            if verbose:
                print(f"\n[Question {question_num}/{len(qa_subset)}] (Paper {paper_id})")
                print(f"Q: {question}")

            # Get RAG answer
            rag_result = self.agent.chat(question, verbose=False)
            predicted_answer = rag_result['answer']
            used_retrieval = rag_result['used_retrieval']

            if verbose:
                print(f"RAG Answer: {predicted_answer[:150]}...")
                print(f"Retrieval Used: {'✅' if used_retrieval else '❌'}")

            # Wait before judge call
            if delay > 0:
                time.sleep(delay)

            # Judge the answer
            judgment = self.judge.judge_answer(question, predicted_answer, true_answer)
            is_correct = judgment['correct']

            if is_correct:
                correct_count += 1

            if used_retrieval:
                retrieval_used_count += 1

            if verbose:
                print(f"Judgment: {'✅ CORRECT' if is_correct else '❌ INCORRECT'}")
                print(f"Explanation: {judgment['explanation']}")
                print("-" * 70)

            results.append({
                'question_id': question_id,
                'paper_id': paper_id,
                'question': question,
                'true_answer': true_answer,
                'predicted_answer': predicted_answer,
                'used_retrieval': used_retrieval,
                'correct': is_correct,
                'explanation': judgment['explanation']
            })

        # Calculate metrics
        total = len(results)
        accuracy = correct_count / total if total > 0 else 0
        retrieval_rate = retrieval_used_count / total if total > 0 else 0

        print(f"\n{'='*70}")
        print(f"EVALUATION RESULTS")
        print(f"{'='*70}")
        print(f"Total Questions: {total}")
        print(f"Correct Answers: {correct_count}")
        print(f"Accuracy: {accuracy:.2%}")
        print(f"Retrieval Used: {retrieval_used_count}/{total} ({retrieval_rate:.2%})")
        print(f"{'='*70}\n")

        return {
            'results': results,
            'metrics': {
                'total': total,
                'correct': correct_count,
                'accuracy': accuracy,
                'retrieval_used': retrieval_used_count,
                'retrieval_rate': retrieval_rate
            }
        }

    def save_results(self, evaluation_output: Dict, filename: str = "evaluation_results.csv"):
        """Save evaluation results to CSV."""
        df = pd.DataFrame(evaluation_output['results'])
        df.to_csv(filename, index=False)
        print(f"✅ Results saved to {filename}")