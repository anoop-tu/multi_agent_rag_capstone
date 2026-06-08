"""Short-Term Memory (STM) — in-session working memory stored in TriageState."""
from __future__ import annotations
import uuid
from datetime import datetime

from hospital_triage.state import ShortTermMemory, TriageState


def init_stm(patient_id: str) -> ShortTermMemory:
    """Create a fresh STM for a new patient session."""
    return ShortTermMemory(
        session_id=f"{patient_id}_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8]}",
        intake_notes=[],
        vital_flags=[],
        history_flags=[],
        rag_contexts=[],
        analysis_chain=[],
        agent_outputs={},
    )


def stm_add_note(stm: ShortTermMemory, note: str) -> ShortTermMemory:
    """Append an intake note to STM."""
    return {**stm, "intake_notes": stm["intake_notes"] + [note]}


def stm_add_vital_flag(stm: ShortTermMemory, flag: str) -> ShortTermMemory:
    """Append a critical vital sign flag."""
    return {**stm, "vital_flags": stm["vital_flags"] + [flag]}


def stm_add_history_flag(stm: ShortTermMemory, flag: str) -> ShortTermMemory:
    """Append a relevant history flag."""
    return {**stm, "history_flags": stm["history_flags"] + [flag]}


def stm_add_rag_context(stm: ShortTermMemory, context: str) -> ShortTermMemory:
    """Append a retrieved RAG context snippet."""
    return {**stm, "rag_contexts": stm["rag_contexts"] + [context]}


def stm_add_analysis_step(stm: ShortTermMemory, step: str) -> ShortTermMemory:
    """Append a reasoning step to the analysis chain."""
    return {**stm, "analysis_chain": stm["analysis_chain"] + [step]}


def stm_record_agent_output(
    stm: ShortTermMemory, agent_name: str, output: str
) -> ShortTermMemory:
    """Record an agent's raw output in STM."""
    updated = {**stm["agent_outputs"], agent_name: output}
    return {**stm, "agent_outputs": updated}


def stm_to_summary(stm: ShortTermMemory) -> str:
    """Render STM as a readable summary string for downstream agents."""
    lines = [f"Session: {stm['session_id']}"]
    if stm["vital_flags"]:
        lines.append("VITAL FLAGS: " + " | ".join(stm["vital_flags"]))
    if stm["history_flags"]:
        lines.append("HISTORY FLAGS: " + " | ".join(stm["history_flags"]))
    if stm["analysis_chain"]:
        lines.append("Analysis chain:\n" + "\n".join(f"  - {s}" for s in stm["analysis_chain"]))
    return "\n".join(lines)
