"""Vitals Agent — analyzes vital signs and laboratory values for critical flags."""
from __future__ import annotations
import json

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from hospital_triage.config import settings
from hospital_triage.state import TriageState
from hospital_triage.memory.stm import (
    stm_add_vital_flag,
    stm_add_analysis_step,
    stm_record_agent_output,
)


SYSTEM_PROMPT = """You are a critical care nurse AI agent specializing in vital sign interpretation.

Given a patient's vital signs and lab values, you must:
1. Identify any CRITICAL values (immediate life threat)
2. Identify any CONCERNING values (potential life threat)
3. Identify NORMAL values
4. Calculate shock index (HR/SBP) and comment
5. Comment on any patterns suggesting specific conditions (sepsis, shock, respiratory failure, etc.)

Critical thresholds to always check:
- HR: Critical <40 or >150 bpm | Concerning <50 or >120 bpm
- SBP: Critical <80 mmHg | Concerning <90 or >180 mmHg
- SpO2: Critical <88% | Concerning 88-92%
- RR: Critical <8 or >30/min | Concerning >24/min
- Temperature: Critical <35°C or >40°C | Concerning <36°C or >38.5°C
- GCS: Critical ≤8 | Concerning 9-12
- Lactate: Critical >4 mmol/L | Concerning 2-4 mmol/L
- K+: Critical <2.5 or >6.5 mEq/L

Format your response as:
## Critical Findings
[list any critical values with clinical significance]

## Concerning Values
[list any concerning values]

## Normal Values
[brief note on normal parameters]

## Clinical Pattern Assessment
[patterns suggesting specific conditions]

## Vital Signs Summary
[one-sentence overall assessment]"""


def _extract_vital_flags(analysis: str) -> list[str]:
    """Extract critical and concerning findings from vitals analysis text."""
    flags = []
    for line in analysis.split("\n"):
        if any(kw in line.upper() for kw in ["CRITICAL", "[ALERT]", "CRITICAL FINDING"]):
            flag = line.strip(" -•*")
            if flag and len(flag) > 5:
                flags.append(flag[:120])
    return flags[:10]  # limit to 10 flags


def vitals_node(state: TriageState) -> dict:
    """
    Vitals agent node.
    Analyzes vital signs and lab values, identifies critical findings.
    """
    llm = ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=0.0,  # Zero temp for objective vital sign thresholds
    )

    labs = state.get("lab_values", {})
    intake_summary = state.get("intake_summary", "")
    stm = state.get("stm", {})

    user_content = f"""VITAL SIGNS AND LABORATORY VALUES:
{json.dumps(labs, indent=2)}

INTAKE SUMMARY CONTEXT:
{intake_summary[:500]}

Please analyze these vital signs and lab values comprehensively."""

    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_content)]
    response = llm.invoke(messages)
    vitals_analysis = response.content

    # Extract flags and update STM
    flags = _extract_vital_flags(vitals_analysis)
    for flag in flags:
        stm = stm_add_vital_flag(stm, flag)
    stm = stm_add_analysis_step(stm, f"Vitals: {len(flags)} critical/concerning flags identified")
    stm = stm_record_agent_output(stm, "vitals", vitals_analysis)

    return {
        "vitals_analysis": vitals_analysis,
        "stm": stm,
        "processing_step": "vitals_complete",
        "messages": [response],
    }
