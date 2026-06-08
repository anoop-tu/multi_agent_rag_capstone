"""Intake Agent — normalizes and structures incoming patient data."""
from __future__ import annotations
import json

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from hospital_triage.config import settings
from hospital_triage.state import TriageState
from hospital_triage.memory.stm import (
    init_stm,
    stm_add_note,
    stm_add_analysis_step,
    stm_record_agent_output,
)


SYSTEM_PROMPT = """You are a clinical intake nurse AI agent in a hospital emergency department.
Your job is to review raw patient data and produce a concise, structured clinical intake summary.

Focus on:
1. Chief complaint (most urgent symptom)
2. Onset and duration of symptoms
3. Relevant medical history highlights
4. Current medications and allergies (flag any that are critical)
5. Key demographic factors (age, sex) that affect risk

Output a clear, bulleted clinical summary that downstream triage agents can use.
Be concise. Flag anything that seems immediately concerning with [ALERT].
Do NOT assign a triage priority — that is a separate step."""


def intake_node(state: TriageState) -> dict:
    """
    Intake agent node.
    Normalizes patient input and creates a structured clinical summary.
    Initializes Short-Term Memory for the session.
    """
    llm = ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=0.1,
    )

    patient_id = state.get("patient_id", "UNKNOWN")
    symptoms = state.get("symptoms", "No symptoms provided")
    history = state.get("patient_history", {})
    labs = state.get("lab_values", {})

    user_content = f"""PATIENT DATA:
Patient ID: {patient_id}

SYMPTOMS / CHIEF COMPLAINT:
{symptoms}

PATIENT HISTORY (JSON):
{json.dumps(history, indent=2)}

CURRENT LAB/VITAL VALUES:
{json.dumps(labs, indent=2)}

Please produce a structured clinical intake summary."""

    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_content)]
    response = llm.invoke(messages)
    intake_summary = response.content

    # Initialize STM for this session
    stm = init_stm(patient_id)
    stm = stm_add_note(stm, f"Patient presented with: {symptoms[:200]}")
    stm = stm_add_analysis_step(stm, "Intake: patient data normalized and summarized")
    stm = stm_record_agent_output(stm, "intake", intake_summary)

    return {
        "intake_summary": intake_summary,
        "stm": stm,
        "processing_step": "intake_complete",
        "messages": messages + [response],
        "error": None,
    }
