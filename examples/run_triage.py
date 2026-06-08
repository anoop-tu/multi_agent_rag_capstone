"""
Example: Run the triage system with sample patients.

Usage:
    cd capstone
    uv run python examples/run_triage.py

Requires: GROQ_API_KEY in .env
"""
from __future__ import annotations
import sys
import os

# Allow running from the examples/ directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rich.console import Console
from rich.rule import Rule

from hospital_triage.main import run_triage, _print_triage_result
from hospital_triage.rag.knowledge_base import initialize_knowledge_base

console = Console()

# ── Sample Patient Data ────────────────────────────────────────────────────────

PATIENT_1 = {
    "id": "PT-001",
    "description": "P1 — Cardiac Arrest",
    "symptoms": (
        "Patient brought in by paramedics after collapse at home. "
        "Wife reports patient was watching TV and suddenly became unresponsive approximately 8 minutes ago. "
        "No response to verbal stimuli. Paramedics performed CPR en route. "
        "Brief return of spontaneous circulation (ROSC) in ambulance but currently unresponsive. "
        "No known prior cardiac history per wife."
    ),
    "history": {
        "age": 58,
        "sex": "Male",
        "weight_kg": 92,
        "conditions": ["hypertension", "type_2_diabetes", "hyperlipidemia"],
        "medications": ["metformin 1000mg BD", "lisinopril 10mg OD", "atorvastatin 40mg ON"],
        "allergies": ["penicillin"],
        "smoking": "ex-smoker (20 pack-years)",
        "alcohol": "social",
        "family_history": "father died of MI age 62",
        "last_seen_well": "2 hours ago",
    },
    "labs": {
        "heart_rate": 38,
        "blood_pressure": "68/40",
        "spo2": 78,
        "respiratory_rate": 6,
        "temperature": 36.1,
        "gcs": 3,
        "blood_glucose": 198,
        "rhythm": "PEA (pulseless electrical activity)",
        "pupils": "fixed and dilated bilaterally",
    },
}

PATIENT_2 = {
    "id": "PT-002",
    "description": "P2 — Suspected STEMI with Shock",
    "symptoms": (
        "65-year-old female presenting with 2 hours of severe crushing central chest pain (9/10). "
        "Pain radiates to left arm and jaw. Associated with profuse sweating, nausea, and vomiting. "
        "Patient is pale, diaphoretic, and in obvious distress. "
        "She denies previous similar episodes. Husband reports she complained of feeling 'off' since yesterday."
    ),
    "history": {
        "age": 65,
        "sex": "Female",
        "weight_kg": 78,
        "conditions": [
            "type_2_diabetes",
            "hypertension",
            "hypothyroidism",
            "chronic_kidney_disease_stage_2",
        ],
        "medications": [
            "metformin 500mg BD",
            "amlodipine 5mg OD",
            "levothyroxine 50mcg OD",
            "aspirin 75mg OD",
        ],
        "allergies": ["sulfa drugs"],
        "smoking": "never",
        "alcohol": "none",
        "family_history": "sister had MI at 60",
        "last_ecg": "12 months ago — normal",
    },
    "labs": {
        "heart_rate": 118,
        "blood_pressure": "86/54",
        "spo2": 91,
        "respiratory_rate": 26,
        "temperature": 37.2,
        "gcs": 14,
        "blood_glucose": 312,
        "troponin_i": "elevated (0.8 ng/mL — ULN 0.04)",
        "ecg_findings": "ST elevation in leads II, III, aVF, V4-V6",
        "lactate": 3.8,
        "creatinine": 1.6,
        "potassium": 4.2,
        "hemoglobin": 10.8,
    },
}

PATIENT_3 = {
    "id": "PT-003",
    "description": "P3/P4 — Minor Injury (Borderline)",
    "symptoms": (
        "28-year-old male presenting with right wrist pain after a fall while skateboarding 1 hour ago. "
        "Reports immediate pain and swelling at the wrist. Able to move fingers with some pain. "
        "No loss of consciousness. No head injury. "
        "Swelling noted over distal radius. Point tenderness. Possible deformity."
    ),
    "history": {
        "age": 28,
        "sex": "Male",
        "weight_kg": 75,
        "conditions": ["asthma (mild, well-controlled)"],
        "medications": ["salbutamol inhaler PRN"],
        "allergies": ["NSAIDs — causes urticaria"],
        "smoking": "never",
        "alcohol": "occasional",
        "family_history": "nil significant",
        "last_tetanus": "5 years ago",
    },
    "labs": {
        "heart_rate": 88,
        "blood_pressure": "122/78",
        "spo2": 98,
        "respiratory_rate": 16,
        "temperature": 37.0,
        "gcs": 15,
        "pain_score": "6/10",
        "right_wrist": "swollen, tender over distal radius, neurovascularly intact",
        "capillary_refill": "< 2 seconds",
    },
}

PATIENTS = [PATIENT_1, PATIENT_2, PATIENT_3]


def run_demo(patient_index: int | None = None) -> None:
    """Run the triage demo for one or all patients."""
    console.print()
    console.print(
        "[bold blue]╔══════════════════════════════════════════════╗\n"
        "║   AI HOSPITAL TRIAGE SYSTEM — DEMO           ║\n"
        "║   Multi-Agent Emergency Department Triage    ║\n"
        "╚══════════════════════════════════════════════╝[/]"
    )

    # Initialize knowledge base once
    console.print("\n[bold]Step 1: Initializing medical knowledge base...[/]")
    with console.status("Loading ChromaDB..."):
        collection = initialize_knowledge_base()
    console.print(f"[green]✓ Knowledge base ready ({collection.count()} chunks)[/]")

    patients = [PATIENTS[patient_index]] if patient_index is not None else PATIENTS

    for i, patient in enumerate(patients):
        console.print()
        console.rule(
            f"[bold]Patient {i + 1}: {patient['id']} — {patient['description']}[/]",
            style="blue",
        )
        console.print(f"[dim]Symptoms: {patient['symptoms'][:150]}...[/]")

        final_state = run_triage(
            patient_id=patient["id"],
            symptoms=patient["symptoms"],
            patient_history=patient["history"],
            lab_values=patient["labs"],
            verbose=True,
        )

        if final_state:
            _print_triage_result(final_state)
        else:
            console.print("[red]No result returned[/]")

        if i < len(patients) - 1:
            console.print("\n[dim]Press Enter to continue to next patient...[/]")
            input()

    console.print(Rule("[bold green]Demo Complete[/]", style="green"))


if __name__ == "__main__":
    # Run single patient if index passed: python examples/run_triage.py 0
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else None
    run_demo(idx)
