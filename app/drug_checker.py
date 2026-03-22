# app/drug_checker.py
import requests
from app.config import OPENFDA_BASE_URL


def     check_drug_interactions(medications: list[str]) -> dict:
    """
    Given a list of medications, check for known interactions
    and warnings using the free OpenFDA API.
    Returns warnings and individual drug info.
    """
    if not medications:
        return {"warnings": [], "drug_info": [], "error": None}

    results = {
        "warnings": [],
        "drug_info": [],
        "error": None
    }

    for drug in medications:
        drug = drug.strip()
        if not drug:
            continue

        try:
            # Query OpenFDA drug label endpoint
            url = f"{OPENFDA_BASE_URL}/label.json"
            params = {
                "search": f'openfda.brand_name:"{drug}" OR openfda.generic_name:"{drug}"',
                "limit": 1
            }
            resp = requests.get(url, params=params, timeout=8)

            if resp.status_code != 200:
                continue

            data = resp.json()
            results_list = data.get("results", [])
            if not results_list:
                continue

            label = results_list[0]

            # Extract key safety info
            drug_entry = {
                "name": drug,
                "warnings": [],
                "contraindications": [],
                "interactions": []
            }

            # Warnings
            warnings = label.get("warnings", [])
            if warnings:
                short = warnings[0][:300]
                drug_entry["warnings"].append(short)
                results["warnings"].append(f"[{drug.upper()}] {short}")

            # Contraindications
            contras = label.get("contraindications", [])
            if contras:
                drug_entry["contraindications"].append(contras[0][:200])

            # Drug interactions section
            interactions = label.get("drug_interactions", [])
            if interactions:
                short_interaction = interactions[0][:300]
                drug_entry["interactions"].append(short_interaction)
                results["warnings"].append(
                    f"[{drug.upper()} INTERACTION] {short_interaction}"
                )

            results["drug_info"].append(drug_entry)

        except requests.exceptions.Timeout:
            results["warnings"].append(f"[{drug.upper()}] OpenFDA timeout — check manually")
        except Exception as e:
            results["error"] = str(e)

    return results


def extract_medications_from_text(text: str) -> list[str]:
    """
    Simple keyword extractor for common medications.
    The LLM reasoning engine will do deeper extraction —
    this is a fast pre-filter pass.
    """
    common_drugs = [
        "aspirin", "ibuprofen", "metformin", "lisinopril", "atorvastatin",
        "amlodipine", "omeprazole", "metoprolol", "losartan", "albuterol",
        "warfarin", "clopidogrel", "insulin", "levothyroxine", "prednisone",
        "amoxicillin", "azithromycin", "ciprofloxacin", "doxycycline",
        "hydrochlorothiazide", "furosemide", "gabapentin", "sertraline",
        "paracetamol", "acetaminophen", "morphine", "codeine", "tramadol",
        "digoxin", "heparin", "enoxaparin", "simvastatin", "rosuvastatin"
    ]

    text_lower = text.lower()
    found = [drug for drug in common_drugs if drug in text_lower]
    return list(set(found))