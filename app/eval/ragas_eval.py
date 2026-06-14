"""
RAGAS-based evaluation using Gemini Flash as judge.

RAGAS metrics chosen:
1. Faithfulness (called "groundedness" in the project spec):
   Fraction of answer claims that are entailed by the retrieved context.
   Low → model hallucinated.

2. Answer Relevancy:
   Semantic similarity between the question and the generated answer.
   Low → model answered something adjacent but not what was asked.

3. Context Recall:
   Fraction of ground-truth statements that can be attributed to retrieved
   context. Requires a reference answer. Low → retrieval missed key passages.

Why Gemini Flash as judge vs GPT-4?
- Free tier. 15 req/min is enough for 50-question experiment.
- Flash is fast; judge calls are the bottleneck in evaluation loops.
- Cross-model judging (Gemini judges Groq responses) avoids self-serving bias.

Fallback: if RAGAS + LangChain setup fails, we use a simpler keyword-overlap
heuristic so the pipeline doesn't crash during development.
"""

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class EvalScores:
    faithfulness: float      # 0–1, higher is better
    answer_relevancy: float  # 0–1
    context_recall: float    # 0–1
    raw: dict                # full RAGAS output


def evaluate_response(
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str,
    google_api_key: str,
) -> EvalScores:
    """
    Run RAGAS evaluation for a single question-answer pair.

    Parameters
    ----------
    question     : The user's original question
    answer       : The LLM's generated answer
    contexts     : List of retrieved context strings
    ground_truth : Reference answer (used for context_recall)
    google_api_key : Gemini API key for the LLM judge
    """
    try:
        return _ragas_evaluate(question, answer, contexts, ground_truth, google_api_key)
    except Exception as e:
        logger.warning("RAGAS evaluation failed (%s); using keyword heuristic", e)
        return _heuristic_evaluate(question, answer, contexts, ground_truth)


def _ragas_evaluate(
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str,
    google_api_key: str,
) -> EvalScores:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy, context_recall
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
    import os

    os.environ["GOOGLE_API_KEY"] = google_api_key

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash-lite",
        google_api_key=google_api_key,
        temperature=0,
    )
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=google_api_key,
    )

    data = {
        "question": [question],
        "answer": [answer],
        "contexts": [contexts],
        "ground_truth": [ground_truth],
    }
    dataset = Dataset.from_dict(data)

    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_recall],
        llm=llm,
        embeddings=embeddings,
    )

    scores = result.to_pandas().iloc[0]
    return EvalScores(
        faithfulness=float(scores.get("faithfulness", 0)),
        answer_relevancy=float(scores.get("answer_relevancy", 0)),
        context_recall=float(scores.get("context_recall", 0)),
        raw=scores.to_dict(),
    )


def _heuristic_evaluate(
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str,
) -> EvalScores:
    """
    Simple keyword-overlap fallback used when RAGAS/API is unavailable.
    Not suitable for publication — only keeps the pipeline running.
    """
    def _overlap(a: str, b: str) -> float:
        wa = set(a.lower().split())
        wb = set(b.lower().split())
        if not wb:
            return 0.0
        return len(wa & wb) / len(wb)

    context_text = " ".join(contexts)
    faithfulness = _overlap(answer, context_text)
    answer_relevancy = _overlap(answer, question)
    context_recall = _overlap(context_text, ground_truth)

    return EvalScores(
        faithfulness=faithfulness,
        answer_relevancy=answer_relevancy,
        context_recall=context_recall,
        raw={"method": "heuristic_keyword_overlap"},
    )
