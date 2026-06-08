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
# Copy the example and fill in your Groq API key
# (or edit .env directly if it already exists)
cp .env.example .env   # Windows: copy .env.example .env
# Set GROQ_API_KEY=<your_key>
```

Get your free API key at: https://console.groq.com/

### 5. Initialize knowledge base (first run only)
```bash
uv run triage init-kb
```
This loads the 4 medical knowledge markdown files, splits them into 512-token chunks, embeds them with `all-MiniLM-L6-v2`, and stores the vectors in ChromaDB.

> **Note — embedding model download**: The first call downloads `all-MiniLM-L6-v2` (~90 MB) from HuggingFace.
> Subsequent runs use the local cache (controlled by `HF_HUB_OFFLINE=1` in `.env`).
>
> **Note — corporate/proxy networks**: The system uses [`truststore`](https://github.com/sethmlarson/truststore) to inject the OS native certificate store into Python SSL. This handles corporate proxies with SSL inspection automatically — no manual cert configuration needed.
>
> **Note — Groq model versions**: The system uses `llama-3.3-70b-versatile` (primary) and `llama-3.1-8b-instant` (fast RAG synthesis). Decommissioned models (e.g. `llama3-8b-8192`) will cause a `BadRequestError` — check [Groq deprecations](https://console.groq.com/docs/deprecations) if you see this.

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

## `.env` Configuration Reference

```bash
# Groq API Configuration
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_FAST_MODEL=llama-3.1-8b-instant

# ChromaDB
CHROMA_PERSIST_DIR=./chroma_db

# Embedding model (uses local HF cache after first download)
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
HF_HUB_OFFLINE=1          # use cached model, skip HF network checks
TRANSFORMERS_OFFLINE=1

# RAG
CHUNK_SIZE=512
CHUNK_OVERLAP=50
RAG_TOP_K=5

# Triage confidence threshold for human review
CONFIDENCE_THRESHOLD=0.70
```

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
├── pyproject.toml              # UV project config + dependencies
├── .env                        # Environment variables (not committed)
├── README.md
└── src/
    └── hospital_triage/
        ├── config.py           # Pydantic settings (lazy-loaded)
        ├── state.py            # TriageState TypedDict + ShortTermMemory
        ├── ssl_patch.py        # truststore SSL injection for corporate proxies
        ├── main.py             # CLI entry point (Typer + Rich)
        ├── agents/
        │   ├── intake.py       # Intake agent — normalizes patient data
        │   ├── vitals.py       # Vital signs analyzer — flags critical values
        │   ├── history.py      # History analyzer — retrieves LTM past visits
        │   ├── rag_retrieval.py # RAG agent — ChromaDB semantic search
        │   ├── triage.py       # Triage decision agent (structured JSON output)
        │   └── human_review.py # Human-in-the-loop interrupt node
        ├── memory/
        │   ├── stm.py          # Short-term memory (in-state per session)
        │   └── ltm.py          # Long-term memory (ChromaDB patient history)
        ├── rag/
        │   ├── chunker.py      # RecursiveCharacterTextSplitter (512 tokens)
        │   ├── knowledge_base.py # Load, chunk, embed, index to ChromaDB
        │   └── retriever.py    # Cosine similarity search over knowledge base
        ├── graph/
        │   └── workflow.py     # LangGraph StateGraph + routing + finalize node
        └── data/
            └── medical_knowledge/
                ├── esi_protocols.md         # ESI triage levels 1–5 with criteria
                ├── vital_signs_reference.md # Critical vital sign thresholds
                ├── emergency_conditions.md  # Common emergency presentations
                └── triage_guidelines.md     # MEWS, qSOFA, decision framework
```

## Troubleshooting

| Error | Cause | Fix |
|-------|-------|-----|
| `groq.BadRequestError: model_decommissioned` | Groq retired `llama3-8b-8192` | Set `GROQ_FAST_MODEL=llama-3.1-8b-instant` in `.env` |
| `SSL: CERTIFICATE_VERIFY_FAILED` | Corporate proxy SSL inspection | Handled automatically by `truststore` — ensure it's installed (`uv sync`) |
| Embedding hangs / timeout on HuggingFace | Corporate proxy blocking HF Hub | Set `HF_HUB_OFFLINE=1` in `.env` (model must be downloaded once first) |
| `ValidationError: groq_api_key missing` | No `.env` file or missing key | Create `.env` with `GROQ_API_KEY=your_key` |
| `FileNotFoundError` on `init-kb` | Knowledge base markdown files missing | Ensure `src/hospital_triage/data/medical_knowledge/*.md` are present |
| ChromaDB collection empty | `init-kb` never run | Run `uv run triage init-kb` once before triage |

## Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM (primary) | Groq API — `llama-3.3-70b-versatile` |
| LLM (fast/RAG) | Groq API — `llama-3.1-8b-instant` |
| Agent Framework | LangGraph (StateGraph + MemorySaver) |
| LLM Orchestration | LangChain |
| Vector Database | ChromaDB (persistent) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Package Manager | uv |
| CLI | Typer + Rich |
| SSL (corporate proxy) | `truststore` — injects OS native cert store |
