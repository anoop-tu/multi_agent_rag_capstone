"""LangGraph workflow — connects all agents into the triage pipeline."""
from __future__ import annotations

from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver

from hospital_triage.state import TriageState
from hospital_triage.agents.intake import intake_node
from hospital_triage.agents.vitals import vitals_node
from hospital_triage.agents.history import history_node
from hospital_triage.agents.rag_retrieval import rag_retrieval_node
from hospital_triage.agents.triage import triage_decision_node
from hospital_triage.agents.human_review import human_review_node
from hospital_triage.memory.ltm import store_patient_visit


# ── Finalize Node ──────────────────────────────────────────────────────────────

def finalize_node(state: TriageState) -> dict:
    """
    Finalize the triage encounter:
    - Persist the visit to Long-Term Memory (ChromaDB)
    - Set the final_priority if not already overridden
    """
    stm = state.get("stm", {})
    session_id = stm.get("session_id", state.get("patient_id", "unknown")) if stm else "unknown"

    final_priority = state.get("final_priority") or state.get("triage_priority", "P4")

    # Persist to LTM
    try:
        store_patient_visit(
            patient_id=state.get("patient_id", "UNKNOWN"),
            symptoms=state.get("symptoms", ""),
            patient_history=state.get("patient_history", {}),
            lab_values=state.get("lab_values", {}),
            triage_priority=final_priority,
            triage_reasoning=state.get("triage_reasoning", ""),
            recommendations=state.get("recommendations", []),
            session_id=session_id,
        )
    except Exception:
        pass  # LTM storage failure should not block the triage result

    return {
        "final_priority": final_priority,
        "processing_step": "finalized",
    }


# ── Routing Logic ──────────────────────────────────────────────────────────────

def route_after_triage(state: TriageState) -> str:
    """
    After triage_decision_node, route to human_review or finalize.

    Rules:
    - P1 / P2  → always human_review (mandatory)
    - confidence < threshold → human_review (doubtful)
    - is_doubtful flag set → human_review
    - otherwise → finalize
    """
    if state.get("requires_human_review", False):
        return "human_review"
    return "finalize"


# ── Graph Construction ─────────────────────────────────────────────────────────

def build_triage_graph(checkpointer: MemorySaver | None = None) -> StateGraph:
    """Build and compile the multi-agent triage LangGraph workflow."""
    workflow = StateGraph(TriageState)

    # Register nodes
    workflow.add_node("intake", intake_node)
    workflow.add_node("vitals_analysis", vitals_node)
    workflow.add_node("history_analysis", history_node)
    workflow.add_node("rag_retrieval", rag_retrieval_node)
    workflow.add_node("triage_decision", triage_decision_node)
    workflow.add_node("human_review", human_review_node)
    workflow.add_node("finalize", finalize_node)

    # Linear pipeline edges
    workflow.add_edge(START, "intake")
    workflow.add_edge("intake", "vitals_analysis")
    workflow.add_edge("vitals_analysis", "history_analysis")
    workflow.add_edge("history_analysis", "rag_retrieval")
    workflow.add_edge("rag_retrieval", "triage_decision")

    # Conditional routing after triage decision
    workflow.add_conditional_edges(
        "triage_decision",
        route_after_triage,
        {"human_review": "human_review", "finalize": "finalize"},
    )

    # Human review always leads to finalize
    workflow.add_edge("human_review", "finalize")
    workflow.add_edge("finalize", END)

    cp = checkpointer or MemorySaver()
    return workflow.compile(checkpointer=cp)


# Singleton graph instance (re-use across requests in same process)
_graph = None


def get_triage_graph() -> StateGraph:
    global _graph
    if _graph is None:
        _graph = build_triage_graph()
    return _graph
