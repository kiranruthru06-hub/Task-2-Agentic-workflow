# Agentic AI Support Triage Workflow

A complete, locally executable multi-stage Agentic AI workflow and Streamlit dashboard for support case triage, authorization enforcement, mock tool routing, and validation auditing using synthetic practice data.

---

## 1. Project Overview

This project implements a deterministic, local 7-stage support triage pipeline in Python (`pandas` + `streamlit`). It ingests synthetic support cases, validates schema and field integrity without mutating raw inputs, classifies intent and action combinations, applies routing and role-based authorization rules, invokes local mock tools, and records structured output and stage-level audit logs.

All inputs are fictional synthetic practice records. No real accounts, credentials, PII, or external APIs are used.

---

## 2. Project Folder Structure

```text
Agentic_AI_Support_Triage/
├── agent_workflow.py          # Main 7-stage modular agent workflow & validation runner
├── app.py                     # Streamlit user interface ("Agentic AI Support Triage System")
├── practice-data.csv          # Unchanged copy of the 24-record synthetic input dataset
├── data-dictionary.csv        # Field definitions and meanings
├── validation-template.csv    # Original validation test template
├── mock-input.json            # Preserved synthetic JSON mock input
├── working-output.csv         # Processed results for all 24 cases
├── validation-results.csv     # Completed validation results with execution evidence
├── audit-log.csv              # Detailed stage-by-stage execution audit trail
├── workflow-architecture.svg  # Visual architecture diagram of all stages & mock tools
├── requirements.txt           # Python dependencies
└── README.md                  # Documentation, setup, architecture, assumptions & limitations
```

---

## 3. Workflow Architecture

Visual diagram: [`workflow-architecture.svg`](workflow-architecture.svg)

```mermaid
flowchart TD
    A["Input CSV (practice-data.csv)"] --> S1["Stage 1: Data Input Agent"]
    S1 --> S2["Stage 2: Input Validation Agent"]
    S2 -- "Invalid / Missing Input" --> S7["Stage 7: Output Agent & Audit Logger"]
    S2 -- "Valid Record" --> S3["Stage 3: Intent Analysis Agent"]
    S3 --> S4["Stage 4: Decision-Making Agent"]
    S4 --> S5["Stage 5: Authorization Agent"]
    S5 --> S6["Stage 6: Mock Tool Execution Agent"]
    S6 -- "allow read" --> T1["TicketReaderTool (Mock Success)"]
    S6 -- "require approval" --> T2["ApprovalRequestTool (Pending)"]
    S6 -- "deny / fallback" --> T3["DenialTool (Rejected)"]
    T1 --> S7
    T2 --> S7
    T3 --> S7
    S7 --> O1["working-output.csv"]
    S7 --> O2["audit-log.csv"]
```

---

## 4. Implemented Agent Stages

| Stage | Class | Responsibility |
| :--- | :--- | :--- |
| **Stage 1** | `DataInputAgent` | Reads CSV/JSON/single-case inputs while preserving `case_id` as text (`dtype=str`, `keep_default_na=False`) and keeping missing values intact. |
| **Stage 2** | `InputValidationAgent` | Validates required schema columns, detects empty/missing fields, verifies `case_id` text format (`^[A-Za-z0-9_-]+$`), and validates supported roles (`agent`, `owner`, `requester`). |
| **Stage 3** | `IntentAnalysisAgent` | Classifies `(intent, requested_action)` into support request type, routing category, and risk level without reading `expected_decision`. |
| **Stage 4** | `DecisionMakingAgent` | Applies deterministic routing rules (Rule 1: `password reset` + `read ticket` -> `allow read`; Rule 2: `billing question` + `change plan` -> `require approval`; Rule 3: `unknown request` + `delete account` -> `deny`; Unsupported -> safe fallback `deny`). |
| **Stage 5** | `AuthorizationAgent` | Checks the user's `role` against policy rules, ensures sensitive plan changes always require approval regardless of role, and enforces safe denial for unauthorized actions or invalid roles. |
| **Stage 6** | `MockToolExecutionAgent` | Routes decisions to one of three local mock tools: `TicketReaderTool`, `ApprovalRequestTool`, or `DenialTool`. Validation failures never reach Stage 6. |
| **Stage 7** | `OutputAgent` | Aggregates stage outputs, compares `observed_decision` against `expected_decision` strictly for verification, and produces `working-output.csv` and `audit-log.csv`. |

---

## 5. Input Fields & Data Dictionary

| Field | Example | Meaning / Constraint |
| :--- | :--- | :--- |
| `case_id` | `CASE-0001` | Synthetic identifier; preserved strictly as text. |
| `intent` | `password reset` | Fictional support intent value. |
| `requested_action` | `read ticket` | Fictional requested action value. |
| `role` | `agent` | Supported roles: `agent`, `owner`, `requester`. |
| `expected_decision` | `allow read` | Reference expectation used **only** in Stage 7 for verification. |

---

## 6. Setup & Execution Instructions

### Prerequisites
- Python 3.10+ (tested on Python 3.13)

### Installation
```bash
cd Agentic_AI_Support_Triage
pip install -r requirements.txt
```

### Option A: Run the CLI Agent Workflow
```bash
python agent_workflow.py
```
This processes all 24 records in `practice-data.csv`, executes the validation test suite, and generates/updates:
- `working-output.csv`
- `audit-log.csv`
- `validation-results.csv`

### Option B: Launch the Streamlit Web Interface
```bash
streamlit run app.py
```
The UI allows you to:
- Upload a custom CSV or run directly on `practice-data.csv` via **Run Workflow**.
- View summary KPIs (Total processed, Allowed, Approval-required, Denied, Invalid).
- Inspect the processed table, individual case stage-by-stage decisions, mock tool JSON payloads, and case audit logs.
- Test ad-hoc single support cases in the sidebar sandbox.
- View validation test results and download all generated CSV deliverables.

---

## 7. Validation Test Coverage

The validation runner (`run_validation_suite` in `agent_workflow.py`) executes live checks against the workflow and saves evidence to `validation-results.csv`:

1. **T01 – Normal input**: Valid `password reset` + `read ticket` executes `TicketReaderTool` with `allow read` (`executed_success`).
2. **T02 – Missing or empty input**: Empty `intent` triggers `validation failure` at Stage 2; original empty field is preserved and zero mock tools execute.
3. **T03 – Constraint violation (unsupported combination)**: Unsupported `(password reset, delete account)` triggers safe fallback `deny` (`RULE-FALLBACK`) via `DenialTool`.
4. **T04 – Constraint violation (invalid role)**: Unsupported role `external_admin` is rejected at Stage 2 before any tool execution.
5. **T05 – Batch verification**: All 24 records in `practice-data.csv` are processed and verified against `expected_decision`.

---

## 8. Assumptions & Limitations

### Assumptions
1. **Supported Roles**: Only `agent`, `owner`, and `requester` are valid operational roles based on `practice-data.csv`.
2. **Safe Fallback for Unsupported Combinations**: Any `(intent, requested_action)` pair outside Rules 1–3 defaults to `deny` (`RULE-FALLBACK`) and routes to `DenialTool` so no unverified action ever executes.
3. **Strict 5-Field Schema**: All five input fields (`case_id`, `intent`, `requested_action`, `role`, `expected_decision`) are expected in uploaded CSVs; `expected_decision` is never read during routing or authorization.
4. **Sensitive Plan Changes**: In accordance with `practice-data.csv`, `change plan` always requires approval (`require approval`) even when initiated by an `owner`.

### Limitations
1. **Rule-Based Classification**: Intent and action matching uses deterministic normalized string matching rather than an external LLM, keeping execution 100% local and reproducible without API keys.
2. **Mock Tool Simulation**: `TicketReaderTool`, `ApprovalRequestTool`, and `DenialTool` generate local synthetic JSON responses only and do not persist ticket state or trigger real approvals.
3. **Single-Batch Memory Model**: Designed for lightweight local CSV batches via `pandas`; very large enterprise datasets would require chunked streaming or database-backed audit storage.
