# app/utils.py
import json
import re
from colorama import Fore, Style, init
init(autoreset=True)

def pretty_print_diagnosis(result: dict):
    print(f"\n{Fore.CYAN}{'='*60}")
    print(f"{Fore.CYAN}  MEDISYNC — DIFFERENTIAL DIAGNOSIS")
    print(f"{Fore.CYAN}{'='*60}\n")

    diagnoses = result.get("diagnoses", [])
    for i, d in enumerate(diagnoses, 1):
        conf = d.get("confidence", 0)
        color = Fore.GREEN if conf >= 0.7 else Fore.YELLOW if conf >= 0.5 else Fore.RED
        print(f"{color}[{i}] {d.get('name', 'Unknown')}")
        print(f"    Confidence : {color}{conf:.0%}")
        print(f"    Reasoning  : {d.get('reasoning', '')}")
        print(f"    Sources    : {', '.join(d.get('sources', ['None']))}\n")

    if result.get("drug_warnings"):
        print(f"{Fore.RED}DRUG INTERACTION WARNINGS:")
        for w in result["drug_warnings"]:
            print(f"  ! {w}")

    print(f"\n{Fore.CYAN}Critique note: {result.get('critique_note', 'N/A')}")
    print(f"{Fore.CYAN}{'='*60}\n")

def extract_json_from_text(text: str) -> dict:
    """Safely extract JSON even if LLM adds extra text around it."""
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                pass
    return {}