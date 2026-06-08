from typing import TypedDict, Annotated, Optional
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class ShortTermMemory(TypedDict):
    """In-session working memory — cleared after each patient encounter."""
    session_id: str
    intake_notes: list[str]        # Sequential notes added by intake agent
    vital_flags: list[str]         # Critical vital sign alerts
    history_flags: list[str]       # Relevant history flags
    rag_contexts: list[str]        # Retrieved medical knowledge snippets
    analysis_chain: list[str]      # Step-by-step reasoning log
    agent_outputs: dict            # Raw outputs from each agent


class TriageState(TypedDict):
    # ── Patient Input ──────────────────────────────────────────────────────────
    patient_id: str
    symptoms: str                  # Free-text symptom notes
    patient_history: dict          # JSON: conditions, meds, allergies, demographics
    lab_values: dict               # BP, heart_rate, spo2, rr, temp, gcs, etc.

    # ── Agent Processing Outputs ───────────────────────────────────────────────
    intake_summary: str            # Structured clinical summary from intake agent
    vitals_analysis: str           # Vital signs interpretation from vitals agent
    history_analysis: str          # Patient history relevance from history agent
    rag_context: str               # Retrieved protocols/knowledge from RAG agent

    # ── Triage Decision ────────────────────────────────────────────────────────
    triage_priority: str           # P1 | P2 | P3 | P4
    triage_reasoning: str          # Clinical reasoning for the decision
    confidence_score: float        # 0.0–1.0 confidence in the decision
    risk_factors: list[str]        # Identified clinical risk factors
    recommendations: list[str]     # Immediate action recommendations
    is_doubtful: bool              # Flag for uncertain/borderline cases

    # ── Human Review (Human-in-the-Loop) ──────────────────────────────────────
    requires_human_review: bool
    human_review_reason: str       # Why human review was triggered
    human_review_completed: bool
    human_feedback: str            # Notes from human reviewer
    reviewer_id: Optional[str]
    final_priority: str            # Priority after human override (if any)

    # ── Memory ─────────────────────────────────────────────────────────────────
    stm: ShortTermMemory           # Short-term memory for current session

    # ── LangGraph Message Tracking ─────────────────────────────────────────────
    messages: Annotated[list[BaseMessage], add_messages]

    # ── Control / Error ────────────────────────────────────────────────────────
    error: Optional[str]
    processing_step: str           # Current processing step name
