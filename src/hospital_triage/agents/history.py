"""History Agent — analyzes patient medical history for relevant risk factors."""
from __future__ import annotations
import json

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from hospital_triage.config import settings
from hospital_triage.state import TriageState
from hospital_triage.memory.ltm import retrieve_patient_history
from hospital_triage.memory.stm import (
    stm_add_history_flag,
    stm_add_analysis_step,
    stm_record_agent_output,
)


SYSTEM_PROMPT = """You are a clinical pharmacist and medical history analyst AI agent.

Given a patient's medical history, current medications, and allergies, analyze:
1. Conditions that could be causing or worsening the current presentation
2. Comorbidities that increase severity or complications risk
3. Medications that may be relevant (overdose, interaction, causing symptoms)
4. Critical allergies relevant to likely treatments
5. Previous similar episodes and their outcomes (if available)
6. Risk stratification modifiers (age, immunocompromised, anticoagulated, etc.)

Flag anything that significantly affects triage priority with [RISK ESCALATOR].
Note anything that should be avoided in treatment with [TREATMENT FLAG].

Format:
## Relevant Conditions
[conditions relevant to current presentation]

## Medication Considerations
[relevant medications, interactions, potential causes]

## Allergy Alerts
[critical allergies]

## Risk Modifiers
[factors that increase or decrease risk]

## Past Visit Summary
[summary of any retrieved past visit history]

## History Impact on Triage
[overall assessment of how history affects urgency]"""


def history_node(state: TriageState) -> dict:
    """
    History agent node.
    Analyzes patient history, retrieves past visits from LTM, identifies risk factors.
    """
    llm = ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=0.1,
    )

    patient_id = state.get("patient_id", "UNKNOWN")
    history = state.get("patient_history", {})
    symptoms = state.get("symptoms", "")
    intake_summary = state.get("intake_summary", "")
    stm = state.get("stm", {})

    # Retrieve past visits from LTM (Long-Term Memory)
    past_visits = retrieve_patient_history(
        patient_id=patient_id,
        query=f"{symptoms} {history.get('conditions', [])}",
        top_k=3,
    )
    past_visits_text = (
        "\n\n".join(past_visits)
        if past_visits
        else "No previous visits found in long-term memory."
    )

    user_content = f"""PATIENT HISTORY (JSON):
{json.dumps(history, indent=2)}

CURRENT PRESENTATION SUMMARY:
{intake_summary[:600]}

PAST VISIT HISTORY (from Long-Term Memory):
{past_visits_text}

Please analyze this patient's history in the context of their current presentation."""

    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_content)]
    response = llm.invoke(messages)
    history_analysis = response.content

    # Extract risk flags from history analysis
    flags = []
    for line in history_analysis.split("\n"):
        if "[RISK ESCALATOR]" in line or "[TREATMENT FLAG]" in line:
            flag = line.strip(" -•*")
            if flag and len(flag) > 5:
                flags.append(flag[:120])

    for flag in flags:
        stm = stm_add_history_flag(stm, flag)
    stm = stm_add_analysis_step(
        stm,
        f"History: {len(flags)} risk escalators found; {len(past_visits)} past visits retrieved",
    )
    stm = stm_record_agent_output(stm, "history", history_analysis)

    return {
        "history_analysis": history_analysis,
        "stm": stm,
        "processing_step": "history_complete",
        "messages": [response],
    }
