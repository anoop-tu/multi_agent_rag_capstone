# 🏥 AI Hospital Triage System

A **multi-agent AI triage system** for hospital emergency departments using LangGraph, LangChain, ChromaDB, and Groq LLMs.

## Architecture

```
Patient Input (symptoms, history, lab values)
         │
    ┌────▼────┐
    │ Intake  │  Normalizes patient data, creates clinical summary
    │  Agent  │  → Initializes Short-Term Memory (STM)
    └────┬────┘
         │
    ┌────▼──────────┐
    │ Vitals Agent  │  Analyzes vital signs, flags critical values
    │               │  → Updates STM with vital flags
    └────┬──────────┘
         │
    ┌────▼───────────┐
    │ History Agent  │  Reviews medical history + retrieves past visits
    │                │  → Queries Long-Term Memory (ChromaDB)
    └────┬───────────┘
         │
    ┌────▼──────────┐
    │  RAG Agent    │  Semantic search over medical knowledge base
    │               │  → Retrieves relevant ESI protocols, vital sign refs
    └────┬──────────┘
         │
    ┌────▼──────────────┐
    │ Triage Decision   │  Synthesizes ALL inputs → P1/P2/P3/P4
    │     Agent         │  Outputs: priority, confidence, reasoning
    └────┬──────────────┘
         │
    ┌────▼──────────────────────────────────────┐
    │ Routing: P1/P2 OR confidence < 0.70?      │
    └────┬──────────────────────┬───────────────┘
         │ YES                  │ NO
    ┌────▼──────────┐      ┌────▼──────┐
    │ Human Review  │      │ Finalize  │
    │  (interrupt)  │      │           │
    └────┬──────────┘      └────┬──────┘
         │                      │
    ┌────▼──────┐               │
    │ Finalize  ├───────────────┘
    │ + LTM     │  Persists visit to ChromaDB LTM
    └───────────┘
```

## Priority Levels

| Priority | Level | Wait Time | Description |
|----------|-------|-----------|-------------|
| P1 | Resuscitation | Immediate | Life-threatening — intervene NOW |
| P2 | Emergent | < 15 min | Potentially life-threatening |
| P3 | Urgent | < 30 min | Stable, needs workup |
| P4 | Semi-Urgent | < 120 min | Minor complaints |

## Memory Design

| Type | Implementation | Storage | Contents |
|------|---------------|---------|----------|
| **STM** | `ShortTermMemory` TypedDict in LangGraph state | In-memory (per session) | Intake notes, vital flags, history flags, RAG contexts, analysis chain |
| **LTM** | ChromaDB persistent collection | Disk (`./chroma_db`) | Medical knowledge base + past patient visits |

## Setup

### 1. Prerequisites
- Python ≥ 3.11
- [uv](https://docs.astral.sh/uv/) package manager

### 2. Install uv
```bash
pip install uv
```

### 3. Clone and setup
```bash
cd capstone
uv sync          # Creates .venv and installs all dependencies
```

### 4. Configure API key
```bash
cp .env.example .env
# Edit .env and set your GROQ_API_KEY
```

Get your free API key at: https://console.groq.com/

### 5. Initialize knowledge base (first run only)
```bash
uv run triage init-kb
```
This loads and chunks the medical knowledge markdown files into ChromaDB.
> **Note**: First run downloads the `all-MiniLM-L6-v2` embedding model (~90MB) from HuggingFace.

## Usage

### Run the demo (3 sample patients: P1/P2/P3)
```bash
uv run python examples/run_triage.py
```

Run a single patient (0-indexed):
```bash
uv run python examples/run_triage.py 0   # P1 cardiac arrest
uv run python examples/run_triage.py 1   # P2 STEMI
uv run python examples/run_triage.py 2   # P3/P4 minor injury
```

### CLI for custom patients
```bash
uv run triage triage \
  --patient-id "PT-100" \
  --symptoms "Patient presents with severe chest pain radiating to left arm, diaphoresis" \
  --history-file patient_history.json \
  --labs-file lab_values.json \
  --verbose
```

### Programmatic usage
```python
from hospital_triage.main import run_triage

result = run_triage(
    patient_id="PT-200",
    symptoms="Severe headache, worst of life, sudden onset, associated with neck stiffness",
    patient_history={
        "age": 42,
        "sex": "Female",
        "conditions": [],
        "medications": [],
        "allergies": [],
    },
    lab_values={
        "heart_rate": 92,
        "blood_pressure": "145/88",
        "spo2": 97,
        "respiratory_rate": 20,
        "temperature": 38.6,
        "gcs": 14,
    },
)

print(f"Triage Priority: {result['final_priority']}")
print(f"Reasoning: {result['triage_reasoning']}")
```

## Human-in-the-Loop

For P1/P2 cases and doubtful cases (confidence < 70%), the system **pauses** and prompts the reviewing clinician:

```
⚠  HUMAN REVIEW REQUIRED
   Mandatory review for P2 priority

Patient ID:          PT-002
Proposed Priority:   P2
Confidence:          84%
Primary Concern:     Suspected STEMI with cardiogenic shock

Critical Vitals:
  HEART_RATE: 118
  BLOOD_PRESSURE: 86/54
  SPO2: 91

Enter your review decision:
Approve proposed priority? (y/n) [y]:
Reviewer ID/Name: dr_smith
```

The clinician can:
- **Approve** the AI decision
- **Override** with a different priority
- Add clinical notes

## Patient History JSON Format

```json
{
  "age": 65,
  "sex": "Female",
  "weight_kg": 78,
  "conditions": ["hypertension", "type_2_diabetes"],
  "medications": ["metformin 500mg BD", "amlodipine 5mg OD"],
  "allergies": ["penicillin"],
  "smoking": "never",
  "alcohol": "occasional"
}
```

## Lab Values JSON Format

```json
{
  "heart_rate": 118,
  "blood_pressure": "86/54",
  "spo2": 91,
  "respiratory_rate": 26,
  "temperature": 37.2,
  "gcs": 14,
  "blood_glucose": 312,
  "troponin_i": "elevated 0.8 ng/mL",
  "lactate": 3.8
}
```

## Project Structure

```
capstone/
├── pyproject.toml              # UV project config
├── .env.example                # Environment variables template
├── README.md
└── src/
    └── hospital_triage/
        ├── config.py           # Pydantic settings
        ├── state.py            # TriageState TypedDict + ShortTermMemory
        ├── main.py             # CLI entry point (Typer)
        ├── agents/
        │   ├── intake.py       # Intake agent
        │   ├── vitals.py       # Vital signs analyzer
        │   ├── history.py      # Patient history analyzer
        │   ├── rag_retrieval.py # RAG knowledge retrieval
        │   ├── triage.py       # Triage decision agent (structured output)
        │   └── human_review.py # Human-in-the-loop interrupt node
        ├── memory/
        │   ├── stm.py          # Short-term memory helpers
        │   └── ltm.py          # Long-term memory (ChromaDB)
        ├── rag/
        │   ├── chunker.py      # RecursiveCharacterTextSplitter
        │   ├── knowledge_base.py # ChromaDB knowledge base init
        │   └── retriever.py    # Semantic search retriever
        ├── graph/
        │   └── workflow.py     # LangGraph StateGraph definition
        └── data/
            └── medical_knowledge/
                ├── esi_protocols.md
                ├── vital_signs_reference.md
                ├── emergency_conditions.md
                └── triage_guidelines.md
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM | Groq API (llama-3.3-70b-versatile) |
| Agent Framework | LangGraph (StateGraph) |
| LLM Orchestration | LangChain |
| Vector Database | ChromaDB |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Package Manager | uv |
| CLI | Typer + Rich |
