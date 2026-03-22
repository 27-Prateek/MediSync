# app/reasoning.py
import json
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from app.config import OLLAMA_MODEL, OLLAMA_BASE_URL, LLM_TEMPERATURE, LLM_MAX_TOKENS
from app.utils import extract_json_from_text

# ── Initialize LLM ────────────────────────────────────────────────────────
llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=LLM_TEMPERATURE,
    num_predict=LLM_MAX_TOKENS,
)

SYSTEM_PROMPT = """You are MediSync, an expert AI clinical decision support assistant.
Your role is to analyze patient cases and provide a differential diagnosis.

STRICT RULES:
1. Always respond with valid JSON only — no prose, no markdown, no explanation outside JSON
2. Base your reasoning ONLY on the provided evidence and patient data
3. Never make up drug names, diseases, or statistics
4. Always cite which evidence source supports each diagnosis
5. Express uncertainty honestly using confidence scores between 0.0 and 1.0
6. Flag any dangerous drug interactions prominently

Your JSON response must follow this exact schema:
{
  "diagnoses": [
    {
      "name": "Disease name",
      "confidence": 0.85,
      "reasoning": "Step-by-step clinical reasoning for this diagnosis",
      "supporting_symptoms": ["symptom1", "symptom2"],
      "sources": ["PubMed:12345", "PubMed:67890"],
      "recommended_tests": ["Test 1", "Test 2"]
    }
  ],
  "drug_warnings": ["Warning 1", "Warning 2"],
  "immediate_concerns": "Any urgent red flags requiring immediate attention",
  "confidence_note": "Overall confidence level and key uncertainties"
}

Return 2-4 diagnoses ranked by confidence. Be thorough but concise."""


def build_reasoning_prompt(
    patient_case: str,
    evidence: list[dict],
    drug_warnings: list[str]
) -> str:
    """Build the full prompt combining patient data + RAG evidence + drug info."""

    evidence_text = ""
    for i, ev in enumerate(evidence, 1):
        evidence_text += f"\n[Evidence {i}] Source: {ev['source']} (relevance: {ev['relevance']})\n"
        evidence_text += f"{ev['text'][:400]}\n"

    drug_section = ""
    if drug_warnings:
        drug_section = "\n## DRUG INTERACTION WARNINGS (from FDA database):\n"
        for w in drug_warnings[:5]:
            drug_section += f"- {w[:200]}\n"
    else:
        drug_section = "\n## DRUG INTERACTIONS: None detected\n"

    prompt = f"""## PATIENT CASE:
{patient_case}

## RETRIEVED MEDICAL EVIDENCE (from PubMed via semantic search):
{evidence_text}
{drug_section}

## YOUR TASK:
Analyze this patient case using the evidence above.
Provide a differential diagnosis ranked by likelihood.
Respond with ONLY valid JSON matching the schema. No other text."""

    return prompt


def run_reasoning(
    patient_case: str,
    evidence: list[dict],
    drug_warnings: list[str]
) -> dict:
    """
    Core reasoning function — sends patient case + evidence to Mistral Nemo
    and returns structured differential diagnosis.
    """
    print("[Reasoning] Sending case to Mistral Nemo...")

    prompt = build_reasoning_prompt(patient_case, evidence, drug_warnings)

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=prompt)
    ]

    try:
        response = llm.invoke(messages)
        raw = response.content.strip()
        print(f"[Reasoning] Raw response length: {len(raw)} chars")

        result = extract_json_from_text(raw)

        if not result or "diagnoses" not in result:
            print("[Reasoning] JSON parse failed — returning fallback")
            return _fallback_response(patient_case)

        # Ensure all required fields exist
        result.setdefault("drug_warnings", drug_warnings[:3])
        result.setdefault("immediate_concerns", "None identified")
        result.setdefault("confidence_note", "Based on available evidence")

        print(f"[Reasoning] Generated {len(result['diagnoses'])} diagnoses")
        return result

    except Exception as e:
        print(f"[Reasoning] Error: {e}")
        return _fallback_response(patient_case)


def _fallback_response(patient_case: str) -> dict:
    """Fallback if LLM fails to return valid JSON."""
    return {
        "diagnoses": [{
            "name": "Unable to generate diagnosis",
            "confidence": 0.0,
            "reasoning": "The model failed to return a valid response. Please try again.",
            "supporting_symptoms": [],
            "sources": [],
            "recommended_tests": ["Manual clinical review required"]
        }],
        "drug_warnings": [],
        "immediate_concerns": "Manual review required",
        "confidence_note": "System error — please retry"
    }