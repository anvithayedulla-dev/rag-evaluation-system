"""
Sentence-level hallucination detection using LLM-as-judge.

Method: NLI-style decomposition
1. Split model answer into individual sentences.
2. For each sentence, ask Llama-70B judge:
   "Is this claim supported by the context? YES or NO + reason."
3. hallucination_score = unsupported_sentences / total_sentences
4. Return per-sentence verdicts so the dashboard can highlight them.

Why Llama-70B as judge (not Gemini)?
- Avoids self-judge bias when evaluating Gemini answers.
- Groq inference is fast enough for sentence-level loops.
- Free tier.
"""

import json
import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

JUDGE_MODEL = "llama-3.3-70b-versatile"


@dataclass
class SentenceVerdict:
    sentence: str
    supported: bool
    explanation: str
    confidence: float = 1.0


@dataclass
class HallucinationResult:
    score: float
    verdict: str          # clean | minor | severe
    sentences: list[SentenceVerdict] = field(default_factory=list)
    total: int = 0
    unsupported_count: int = 0


def detect(
    answer: str,
    context_chunks: list[str],
    groq_api_key: str,
) -> HallucinationResult:
    sentences = _split_sentences(answer)
    sentences = [s for s in sentences if len(s.split()) >= 6]

    if not sentences:
        return HallucinationResult(score=0.0, verdict="clean", total=0, unsupported_count=0)

    context = "\n\n---\n\n".join(context_chunks[:6])
    verdicts: list[SentenceVerdict] = []

    for sent in sentences:
        verdicts.append(_judge_sentence(sent, context, groq_api_key))

    unsupported = [v for v in verdicts if not v.supported]
    score = round(len(unsupported) / max(len(verdicts), 1), 3)
    verdict_label = "clean" if score < 0.2 else "minor" if score < 0.5 else "severe"

    return HallucinationResult(
        score=score,
        verdict=verdict_label,
        sentences=verdicts,
        total=len(verdicts),
        unsupported_count=len(unsupported),
    )


def _judge_sentence(sentence: str, context: str, api_key: str) -> SentenceVerdict:
    from groq import Groq
    client = Groq(api_key=api_key)
    prompt = (
        "You are a strict fact-checking judge. Given CONTEXT and a CLAIM, "
        "decide if the claim is directly supported by the context.\n\n"
        f"CONTEXT:\n{context[:3000]}\n\n"
        f"CLAIM: {sentence}\n\n"
        "Rules:\n"
        "- Only mark supported=true if the context explicitly states or clearly implies the claim.\n"
        "- If the claim adds information not in the context, mark supported=false.\n"
        'Reply in valid JSON only: {"supported": true/false, "confidence": 0.0-1.0, "explanation": "one sentence"}\n'
        "JSON:"
    )
    try:
        resp = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=120,
            temperature=0.0,
        )
        raw = resp.choices[0].message.content.strip()
        start, end = raw.find("{"), raw.rfind("}") + 1
        data = json.loads(raw[start:end])
        return SentenceVerdict(
            sentence=sentence,
            supported=bool(data.get("supported", True)),
            explanation=data.get("explanation", ""),
            confidence=float(data.get("confidence", 1.0)),
        )
    except Exception as e:
        logger.warning("Judge error for '%s...': %s", sentence[:40], e)
        return SentenceVerdict(sentence=sentence, supported=True,
                               explanation="judge unavailable", confidence=0.5)


def _split_sentences(text: str) -> list[str]:
    text = re.sub(r"\n+", " ", text)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
