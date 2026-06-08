"""Triage Decision Agent — makes the final P1–P4 priority decision."""
from __future__ import annotations
import json

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field

from hospital_triage.config import settings
from hospital_triage.state import TriageState
from hospital_triage.memory.stm import stm_add_analysis_step, stm_record_agent_output


SYSTEM_PROMPT = """You are a senior emergency physician AI agent making the final triage decision.

You have complete patient information from all previous assessment agents. Your task is to:
1. Synthesize ALL available information (intake summary, vitals analysis, history analysis, medical knowledge)
2. Assign a triage priority level: P1, P2, P3, or P4
3. Provide clinical reasoning for the decision
4. Identify key risk factors
5. Give immediate action recommendations
6. Assess your confidence in this decision (0.0–1.0)
7. Flag if the case is doubtful/borderline

PRIORITY DEFINITIONS:
- P1 (Resuscitation): Immediate life threat — requires intervention NOW. 0-minute wait.
- P2 (Emergent): Potential life threat or high-risk scenario. <15 minute wait.
- P3 (Urgent): Stable vitals, multiple resources needed. <30 minute wait.
- P4 (Semi-urgent): Stable, minimal resources needed. <60-120 minute wait.

CONFIDENCE GUIDANCE:
- > 0.85: Clear-cut case, confident decision
- 0.70–0.85: Probable, some uncertainty
- < 0.70: Doubtful/borderline — human review strongly recommended

Always err on the side of caution: when in doubt, escalate.
A patient triaged too low is more dangerous than one triaged too high.

Respond ONLY with valid JSON matching the schema provided."""


class TriageDecision(BaseModel):
    priority: str = Field(
        description="Triage priority: exactly one of P1, P2, P3, P4"
    )
    confidence: float = Field(
        description="Confidence score between 0.0 and 1.0", ge=0.0, le=1.0
    )
    reasoning: str = Field(
        description="Detailed clinical reasoning (2-4 sentences)"
    )
    risk_factors: list[str] = Field(
        description="List of key clinical risk factors identified (max 8)"
    )
    recommendations: list[str] = Field(
        description="Immediate action recommendations for clinical team (max 8)"
    )
    is_doubtful: bool = Field(
        description="True if the case is uncertain, borderline, or requires expert judgment"
    )
    primary_concern: str = Field(
        description="One-line chief clinical concern driving the priority"
    )


def triage_decision_node(state: TriageState) -> dict:
    """
    Triage decision agent node.
    Synthesizes all prior agent outputs and makes the P1-P4 decision.
    """
    llm = ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=0.05,
    )

    structured_llm = llm.with_structured_output(TriageDecision)

    stm = state.get("stm", {})
    stm_summary = ""
    if stm:
        vital_flags = stm.get("vital_flags", [])
        history_flags = stm.get("history_flags", [])
        if vital_flags:
            stm_summary += f"\nCritical Vital Flags: {'; '.join(vital_flags[:5])}"
        if history_flags:
            stm_summary += f"\nHistory Risk Flags: {'; '.join(history_flags[:5])}"

    user_content = f"""COMPLETE PATIENT ASSESSMENT:

=== INTAKE SUMMARY ===
{state.get('intake_summary', 'Not available')}

=== VITALS ANALYSIS ===
{state.get('vitals_analysis', 'Not available')}

=== HISTORY ANALYSIS ===
{state.get('history_analysis', 'Not available')}

=== MEDICAL KNOWLEDGE (RAG) ===
{state.get('rag_context', 'Not available')}

=== SHORT-TERM MEMORY FLAGS ===
{stm_summary if stm_summary else 'No flags'}

=== LAB VALUES ===
{json.dumps(state.get('lab_values', {}), indent=2)}

Based on this complete assessment, make your triage decision."""

    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_content)]

    decision: TriageDecision = structured_llm.invoke(messages)

    # Determine if human review is needed
    requires_review = (
        decision.priority in ("P1", "P2")
        or decision.confidence < settings.confidence_threshold
        or decision.is_doubtful
    )

    review_reason = ""
    if decision.priority in ("P1", "P2"):
        review_reason = f"Mandatory review for {decision.priority} priority"
    elif decision.confidence < settings.confidence_threshold:
        review_reason = f"Low confidence ({decision.confidence:.2f}) — borderline case"
    elif decision.is_doubtful:
        review_reason = "Case flagged as doubtful by triage agent"

    stm = stm_add_analysis_step(
        stm,
        f"Triage decision: {decision.priority} | confidence={decision.confidence:.2f} | "
        f"review_needed={requires_review}",
    )
    stm = stm_record_agent_output(stm, "triage", decision.model_dump_json())

    return {
        "triage_priority": decision.priority,
        "triage_reasoning": decision.reasoning,
        "confidence_score": decision.confidence,
        "risk_factors": decision.risk_factors,
        "recommendations": decision.recommendations,
        "is_doubtful": decision.is_doubtful,
        "requires_human_review": requires_review,
        "human_review_reason": review_reason,
        "human_review_completed": False,
        "final_priority": decision.priority,  # may be overridden by human
        "stm": stm,
        "processing_step": "triage_decision_complete",
        "messages": [messages[-1]],  # keep only the user message to avoid duplication
    }
