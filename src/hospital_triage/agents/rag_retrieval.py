"""RAG Retrieval Agent — queries medical knowledge base for relevant protocols."""
from __future__ import annotations

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from hospital_triage.config import settings
from hospital_triage.state import TriageState
from hospital_triage.rag.retriever import retrieve_medical_context, format_context
from hospital_triage.memory.stm import (
    stm_add_rag_context,
    stm_add_analysis_step,
    stm_record_agent_output,
)


SYSTEM_PROMPT = """You are a medical knowledge synthesis AI agent.

You have been provided with retrieved excerpts from emergency medicine protocols and guidelines.
Your job is to:
1. Identify which retrieved protocols are most relevant to this specific patient
2. Extract the key decision-relevant criteria
3. Highlight any specific triage thresholds or time-sensitive actions
4. Summarize the applicable guidelines in 200-300 words

Focus only on information directly applicable to the current patient.
Do NOT make a triage decision — just synthesize the relevant knowledge."""


def rag_retrieval_node(state: TriageState) -> dict:
    """
    RAG retrieval agent node.
    Builds a targeted query from all gathered context, retrieves relevant
    medical protocols from ChromaDB, and synthesizes them for the triage agent.
    """
    llm = ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_fast_model,  # Use faster model for retrieval/synthesis
        temperature=0.1,
    )

    symptoms = state.get("symptoms", "")
    vitals_analysis = state.get("vitals_analysis", "")
    history_analysis = state.get("history_analysis", "")
    lab_values = state.get("lab_values", {})
    stm = state.get("stm", {})

    # Build a rich query for semantic search
    vital_flags = stm.get("vital_flags", []) if stm else []
    history_flags = stm.get("history_flags", []) if stm else []

    query_parts = [symptoms[:300]]
    if vital_flags:
        query_parts.append(" ".join(vital_flags[:3]))
    if history_flags:
        query_parts.append(" ".join(history_flags[:3]))

    # Add key vitals to query
    if lab_values:
        hr = lab_values.get("heart_rate") or lab_values.get("hr")
        spo2 = lab_values.get("spo2") or lab_values.get("oxygen_saturation")
        bp = lab_values.get("bp") or lab_values.get("blood_pressure")
        if spo2 and float(str(spo2).split("/")[0]) < 92:
            query_parts.append("low oxygen saturation hypoxia respiratory distress")
        if hr and float(str(hr)) > 120:
            query_parts.append("tachycardia")
        if bp:
            sbp_str = str(bp).split("/")[0].strip()
            try:
                if float(sbp_str) < 90:
                    query_parts.append("hypotension shock")
            except ValueError:
                pass

    search_query = " ".join(query_parts)

    # Retrieve relevant knowledge chunks
    snippets = retrieve_medical_context(search_query, top_k=settings.rag_top_k)
    raw_context = format_context(snippets)

    # Synthesize the retrieved context with LLM
    user_content = f"""PATIENT CONTEXT:
Symptoms: {symptoms[:400]}

Vitals Analysis Summary: {vitals_analysis[:400]}

History Analysis Summary: {history_analysis[:400]}

RETRIEVED MEDICAL KNOWLEDGE:
{raw_context}

Please synthesize the relevant knowledge for this specific patient case."""

    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_content)]
    response = llm.invoke(messages)
    synthesized_context = response.content

    # Update STM
    stm = stm_add_rag_context(stm, synthesized_context[:500])
    stm = stm_add_analysis_step(
        stm, f"RAG: retrieved {len(snippets)} chunks, synthesized to {len(synthesized_context)} chars"
    )
    stm = stm_record_agent_output(stm, "rag_retrieval", synthesized_context)

    return {
        "rag_context": synthesized_context,
        "stm": stm,
        "processing_step": "rag_complete",
        "messages": [response],
    }
