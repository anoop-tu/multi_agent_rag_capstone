"""Main CLI — run the hospital triage system interactively."""
from __future__ import annotations
import json
import sys
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint
from langgraph.types import Command

from hospital_triage.graph.workflow import get_triage_graph
from hospital_triage.rag.knowledge_base import initialize_knowledge_base

app = typer.Typer(help="AI Hospital Triage System — Emergency Department")
console = Console()

PRIORITY_COLORS = {
    "P1": "[bold red]",
    "P2": "[bold orange3]",
    "P3": "[bold yellow]",
    "P4": "[bold green]",
}

PRIORITY_LABELS = {
    "P1": "RESUSCITATION — Immediate",
    "P2": "EMERGENT — <15 minutes",
    "P3": "URGENT — <30 minutes",
    "P4": "SEMI-URGENT — <60-120 minutes",
}


def _print_triage_result(state: dict) -> None:
    """Print the final triage result with rich formatting."""
    priority = state.get("final_priority") or state.get("triage_priority", "UNKNOWN")
    color = PRIORITY_COLORS.get(priority, "[white]")
    label = PRIORITY_LABELS.get(priority, "Unknown Priority")
    confidence = state.get("confidence_score", 0.0)
    human_done = state.get("human_review_completed", False)

    console.print()
    console.print(
        Panel(
            f"{color}◉  {priority} — {label}[/]\n"
            f"[dim]Confidence: {confidence:.0%}{'  |  ✓ Human Reviewed' if human_done else ''}[/]",
            title="[bold]TRIAGE RESULT[/]",
            border_style="red" if priority == "P1" else ("orange3" if priority == "P2" else "yellow"),
            expand=False,
        )
    )

    console.print(f"\n[bold]Clinical Reasoning:[/]\n{state.get('triage_reasoning', '')}")

    risk_factors = state.get("risk_factors", [])
    if risk_factors:
        console.print("\n[bold]Risk Factors:[/]")
        for rf in risk_factors:
            console.print(f"  • {rf}")

    recs = state.get("recommendations", [])
    if recs:
        console.print("\n[bold]Immediate Recommendations:[/]")
        for i, rec in enumerate(recs, 1):
            console.print(f"  {i}. {rec}")

    human_feedback = state.get("human_feedback", "")
    if human_feedback:
        console.print(f"\n[bold]Reviewer Notes:[/] {human_feedback}")

    console.print()


def _handle_human_review(graph, config: dict, state: dict) -> dict:
    """
    Interactive CLI handler for human-in-the-loop review.
    Presents interrupt payload, collects clinician input, resumes graph.
    """
    graph_state = graph.get_state(config)

    # Find interrupt payloads
    interrupt_payloads = []
    for task in graph_state.tasks:
        interrupt_payloads.extend(task.interrupts)

    if not interrupt_payloads:
        return state

    payload = interrupt_payloads[0].value

    console.print()
    console.print(
        Panel(
            f"[bold yellow]⚠  HUMAN REVIEW REQUIRED[/]\n"
            f"[dim]{payload.get('review_reason', 'Review requested')}[/]",
            border_style="yellow",
        )
    )

    # Display key information
    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_row("[bold]Patient ID:[/]", str(payload.get("patient_id", "")))
    table.add_row(
        "[bold]Proposed Priority:[/]",
        f"{PRIORITY_COLORS.get(payload.get('proposed_priority', ''), '[white]')}"
        f"{payload.get('proposed_priority', 'UNKNOWN')}[/]",
    )
    table.add_row(
        "[bold]Confidence:[/]", f"{payload.get('confidence_score', 0):.0%}"
    )
    table.add_row(
        "[bold]Is Doubtful:[/]", "Yes" if payload.get("is_doubtful") else "No"
    )
    table.add_row("[bold]Primary Concern:[/]", payload.get("primary_concern", "")[:100])
    console.print(table)

    if payload.get("vitals_summary"):
        console.print(f"\n[bold]Critical Vitals:[/]\n{payload['vitals_summary']}")

    risk_factors = payload.get("risk_factors", [])
    if risk_factors:
        console.print("\n[bold]Risk Factors:[/]")
        for rf in risk_factors[:5]:
            console.print(f"  • {rf}")

    recs = payload.get("recommendations", [])
    if recs:
        console.print("\n[bold]Recommendations:[/]")
        for rec in recs[:5]:
            console.print(f"  - {rec}")

    console.print(f"\n[dim]{payload.get('instructions', '')}[/]")

    # Collect reviewer decision
    console.print("\n[bold cyan]Enter your review decision:[/]")
    approved_input = typer.prompt(
        "Approve proposed priority? (y/n)", default="y"
    )
    approved = approved_input.strip().lower() in ("y", "yes", "1", "true")

    override_priority = payload.get("proposed_priority", "P2")
    if not approved:
        override_priority = typer.prompt(
            "Override priority (P1/P2/P3/P4)", default=payload.get("proposed_priority", "P2")
        ).upper()

    reviewer_notes = typer.prompt("Clinical notes (press Enter to skip)", default="")
    reviewer_id = typer.prompt("Reviewer ID/Name", default="ER_physician")

    human_response = {
        "approved": approved,
        "override_priority": override_priority,
        "reviewer_notes": reviewer_notes,
        "reviewer_id": reviewer_id,
    }

    console.print("\n[dim]Resuming triage workflow with your decision...[/]")

    # Resume the graph with human response
    final_state = None
    for chunk in graph.stream(Command(resume=human_response), config=config, stream_mode="values"):
        final_state = chunk

    return final_state or state


def run_triage(
    patient_id: str,
    symptoms: str,
    patient_history: dict,
    lab_values: dict,
    verbose: bool = False,
) -> dict:
    """
    Run the full triage pipeline for a patient.

    Handles the interrupt loop automatically (CLI mode).
    Returns the final triage state.
    """
    graph = get_triage_graph()
    config = {"configurable": {"thread_id": patient_id}}

    initial_state = {
        "patient_id": patient_id,
        "symptoms": symptoms,
        "patient_history": patient_history,
        "lab_values": lab_values,
        "messages": [],
        "error": None,
        "processing_step": "started",
    }

    if verbose:
        console.print(f"\n[bold]Starting triage for patient {patient_id}...[/]")

    # Run graph — will pause at interrupt() if human review needed
    with console.status("[bold green]Processing patient data..."):
        final_state = None
        for chunk in graph.stream(initial_state, config=config, stream_mode="values"):
            final_state = chunk
            if verbose:
                step = chunk.get("processing_step", "")
                if step:
                    console.log(f"[dim]→ {step}[/]")

    # Check if graph is waiting for human input
    graph_state = graph.get_state(config)
    needs_interrupt = any(task.interrupts for task in graph_state.tasks)

    if needs_interrupt:
        final_state = _handle_human_review(graph, config, final_state)

    return final_state


@app.command()
def triage(
    patient_id: str = typer.Option(..., "--patient-id", "-p", help="Patient ID"),
    symptoms_file: Optional[str] = typer.Option(
        None, "--symptoms-file", "-s", help="Path to symptoms text file"
    ),
    symptoms_text: Optional[str] = typer.Option(
        None, "--symptoms", help="Symptoms as inline text"
    ),
    history_file: str = typer.Option(..., "--history-file", "-h", help="Path to patient history JSON"),
    labs_file: str = typer.Option(..., "--labs-file", "-l", help="Path to lab values JSON"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show processing steps"),
) -> None:
    """Run triage for a single patient."""
    # Load inputs
    if symptoms_file:
        with open(symptoms_file) as f:
            symptoms = f.read()
    elif symptoms_text:
        symptoms = symptoms_text
    else:
        console.print("[red]Error: provide --symptoms or --symptoms-file[/]")
        raise typer.Exit(1)

    with open(history_file) as f:
        patient_history = json.load(f)

    with open(labs_file) as f:
        lab_values = json.load(f)

    final_state = run_triage(patient_id, symptoms, patient_history, lab_values, verbose)

    if final_state:
        _print_triage_result(final_state)
    else:
        console.print("[red]Triage failed — no output produced[/]")
        raise typer.Exit(1)


@app.command()
def init_kb(
    force: bool = typer.Option(False, "--force", "-f", help="Force reload knowledge base"),
) -> None:
    """Initialize or reload the medical knowledge base in ChromaDB."""
    console.print("[bold]Initializing medical knowledge base...[/]")
    with console.status("Loading and chunking documents..."):
        collection = initialize_knowledge_base(force_reload=force)
    console.print(
        f"[green]✓ Knowledge base ready: {collection.count()} chunks in ChromaDB[/]"
    )


if __name__ == "__main__":
    app()
