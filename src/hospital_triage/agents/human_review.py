"""Human Review Node — pauses the graph for clinician review using LangGraph interrupt."""
from __future__ import annotations
import json

from langgraph.types import interrupt

from hospital_triage.state import TriageState
from hospital_triage.memory.stm import stm_add_analysis_step, stm_record_agent_output


def human_review_node(state: TriageState) -> dict:
    """
    Human-in-the-loop node.

    This node uses LangGraph's interrupt() to pause the graph and present the
    case to a clinician for review. Execution resumes when the clinician provides
    their decision via Command(resume=...).

    Triggered for:
    - All P1 and P2 cases (mandatory review)
    - Cases with confidence < CONFIDENCE_THRESHOLD (doubtful cases)
    """
    stm = state.get("stm", {})

    # Build the review payload presented to the human reviewer
    review_payload = {
        "patient_id": state.get("patient_id"),
        "review_reason": state.get("human_review_reason", "Human review required"),
        "proposed_priority": state.get("triage_priority"),
        "confidence_score": state.get("confidence_score"),
        "is_doubtful": state.get("is_doubtful", False),
        "primary_concern": state.get("triage_reasoning", ""),
        "risk_factors": state.get("risk_factors", []),
        "recommendations": state.get("recommendations", []),
        "vitals_summary": _extract_critical_vitals(state),
        "instructions": (
            "Please review this triage decision and respond with a JSON object:\n"
            "{\n"
            '  "approved": true/false,\n'
            '  "override_priority": "P1"/"P2"/"P3"/"P4" (only if not approved),\n'
            '  "reviewer_notes": "your clinical notes",\n'
            '  "reviewer_id": "your employee ID or name"\n'
            "}"
        ),
    }

    # INTERRUPT: graph pauses here, reviewer sees review_payload
    human_response = interrupt(review_payload)

    # Process human response (resumes after Command(resume=human_response))
    approved = human_response.get("approved", True)
    override_priority = human_response.get("override_priority", state.get("triage_priority"))
    reviewer_notes = human_response.get("reviewer_notes", "")
    reviewer_id = human_response.get("reviewer_id", "unknown")

    final_priority = state.get("triage_priority") if approved else override_priority

    stm = stm_add_analysis_step(
        stm,
        f"Human review by {reviewer_id}: {'approved' if approved else f'overridden to {override_priority}'}",
    )
    stm = stm_record_agent_output(stm, "human_review", json.dumps(human_response))

    return {
        "human_review_completed": True,
        "human_feedback": reviewer_notes,
        "reviewer_id": reviewer_id,
        "final_priority": final_priority,
        "stm": stm,
        "processing_step": "human_review_complete",
    }


def _extract_critical_vitals(state: TriageState) -> str:
    """Helper: extract key vitals for the human review display."""
    labs = state.get("lab_values", {})
    lines = []
    for key in ["heart_rate", "hr", "blood_pressure", "bp", "spo2",
                "respiratory_rate", "rr", "temperature", "temp", "gcs"]:
        if key in labs:
            lines.append(f"  {key.upper()}: {labs[key]}")
    return "\n".join(lines) if lines else "  No vitals available"
