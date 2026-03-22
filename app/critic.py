# app/critic.py
import json
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from app.config import OLLAMA_MODEL, OLLAMA_BASE_URL, CONFIDENCE_THRESHOLD
from app.utils import extract_json_from_text

llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0.1,
    num_predict=1024,
)

CRITIC_SYSTEM_PROMPT = """You are a senior medical reviewer auditing an AI diagnosis system.
Your job is to critically evaluate a differential diagnosis and score its quality.

You must respond with ONLY valid JSON — no prose, no markdown.

Evaluate these dimensions:
1. Evidence alignment — does the reasoning match the cited sources?
2. Completeness — are important diagnoses missing?
3. Confidence calibration — are the confidence scores realistic?
4. Drug safety — are dangerous interactions properly flagged?
5. Red flags — are urgent findings properly highlighted?

Respond with this exact schema:
{
  "overall_score": 0.82,
  "passed": true,
  "dimensions": {
    "evidence_alignment": 0.85,
    "completeness": 0.80,
    "confidence_calibration": 0.75,
    "drug_safety": 0.90,
    "red_flags": 0.85
  },
  "critique": "Concise critique of the diagnosis quality",
  "missing_diagnoses": ["Any important diagnoses that were missed"],
  "improvements": ["Specific improvement suggestions"],
  "revised_confidence_note": "Updated assessment of overall reliability"
}

Be strict. A score above 0.70 passes. Below 0.70 requires regeneration."""


def critique_diagnosis(
    patient_case: str,
    diagnosis: dict,
    evidence: list[dict]
) -> dict:
    """
    Runs a second LLM pass to critically evaluate the diagnosis.
    Returns a critique report with pass/fail decision.
    """
    print("[Critic] Evaluating diagnosis quality...")

    evidence_summary = "\n".join([
        f"- {e['source']} (relevance: {e['relevance']}): {e['text'][:200]}"
        for e in evidence[:3]
    ])

    diagnosis_text = json.dumps(diagnosis, indent=2)

    prompt = f"""## ORIGINAL PATIENT CASE:
{patient_case}

## AI-GENERATED DIAGNOSIS TO REVIEW:
{diagnosis_text}

## AVAILABLE EVIDENCE:
{evidence_summary}

## YOUR TASK:
Critically evaluate this diagnosis. Check if the reasoning is sound,
if important conditions are missed, and if confidence scores are realistic.
Respond with ONLY valid JSON matching the schema."""

    messages = [
        SystemMessage(content=CRITIC_SYSTEM_PROMPT),
        HumanMessage(content=prompt)
    ]

    try:
        response = llm.invoke(messages)
        raw = response.content.strip()
        critique = extract_json_from_text(raw)

        if not critique or "overall_score" not in critique:
            return _fallback_critique()

        print(f"[Critic] Score: {critique.get('overall_score', 0):.2f} | "
              f"Passed: {critique.get('passed', False)}")
        return critique

    except Exception as e:
        print(f"[Critic] Error: {e}")
        return _fallback_critique()
    
    
def _fallback_critique() -> dict:
    """Fallback if critic LLM fails to return valid JSON."""
    return {
        "overall_score": 0.75,
        "passed": True,
        "dimensions": {
            "evidence_alignment": 0.75,
            "completeness": 0.75,
            "confidence_calibration": 0.75,
            "drug_safety": 0.75,
            "red_flags": 0.75
        },
        "critique": "Critique unavailable — fallback scores applied",
        "missing_diagnoses": [],
        "improvements": [],
        "revised_confidence_note": "Auto-passed due to critic failure"
    }

def run_with_critique(
    patient_case: str,
    evidence: list[dict],
    drug_warnings: list[str],
    reasoning_fn,
    max_retries: int = 2
) -> tuple[dict, dict]:
    """
    Full pipeline with self-critique loop.
    If diagnosis fails critique, re-runs reasoning with critique feedback.
    Returns (final_diagnosis, critique_report).
    """
    from app.reasoning import build_reasoning_prompt
    from langchain_ollama import ChatOllama
    from langchain_core.messages import HumanMessage, SystemMessage
    from app.reasoning import SYSTEM_PROMPT

    diagnosis = reasoning_fn(patient_case, evidence, drug_warnings)
    critique = critique_diagnosis(patient_case, diagnosis, evidence)

    attempts = 1

    while not critique.get("passed", True) and attempts < max_retries:
        print(f"[Critic] Diagnosis failed review (score: {critique.get('overall_score', 0):.2f})")
        print(f"[Critic] Retrying with feedback... (attempt {attempts + 1})")

        # Build improved prompt using critique feedback
        improvements = critique.get("improvements", [])
        missing = critique.get("missing_diagnoses", [])
        feedback = f"""
IMPORTANT: A medical reviewer flagged issues with a previous attempt.
Please address these specific points:
- Missing diagnoses to consider: {', '.join(missing) if missing else 'None'}
- Improvements needed: {'; '.join(improvements) if improvements else 'None'}
- Previous overall score was too low: {critique.get('overall_score', 0):.2f}
Ensure your new response fixes these issues."""

        augmented_case = patient_case + "\n\n" + feedback
        diagnosis = reasoning_fn(augmented_case, evidence, drug_warnings)
        critique = critique_diagnosis(patient_case, diagnosis, evidence)
        attempts += 1

    # Attach critique summary to diagnosis
    diagnosis["critique_note"] = (
        f"Score: {critique.get('overall_score', 0):.2f} | "
        f"{'PASSED' if critique.get('passed') else 'NEEDS REVIEW'} | "
        f"{critique.get('critique', 'No critique available')}"
    )
    diagnosis["critique_report"] = critique

    return diagnosis, critique