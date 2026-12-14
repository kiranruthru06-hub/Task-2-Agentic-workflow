"""
Streamlit User Interface for the Agentic AI Support Triage System.
Runs completely locally using synthetic data and mock tools.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from agent_workflow import (
    BatchWorkflowOutput,
    SupportTriageWorkflow,
    run_validation_suite,
)


BASE_DIR = Path(__file__).resolve().parent
PRACTICE_CSV = BASE_DIR / "practice-data.csv"
DATA_DICTIONARY_CSV = BASE_DIR / "data-dictionary.csv"
VALIDATION_TEMPLATE_CSV = BASE_DIR / "validation-template.csv"
WORKING_OUTPUT_CSV = BASE_DIR / "working-output.csv"
AUDIT_LOG_CSV = BASE_DIR / "audit-log.csv"
VALIDATION_RESULTS_CSV = BASE_DIR / "validation-results.csv"


st.set_page_config(
    page_title="Agentic AI Support Triage System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            background-color: rgba(128, 128, 128, 0.08);
            border: 1px solid rgba(128, 128, 128, 0.2);
            border-radius: 10px;
            padding: 0.75rem 1rem;
        }
        .stage-card {
            border: 1px solid rgba(128, 128, 128, 0.22);
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
            background-color: rgba(128, 128, 128, 0.04);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_session_state() -> None:
    if "batch_output" not in st.session_state:
        st.session_state["batch_output"] = None
    if "validation_df" not in st.session_state:
        if VALIDATION_RESULTS_CSV.exists():
            st.session_state["validation_df"] = pd.read_csv(
                VALIDATION_RESULTS_CSV, dtype=str, keep_default_na=False
            )
        else:
            st.session_state["validation_df"] = None
    if "source_label" not in st.session_state:
        st.session_state["source_label"] = "practice-data.csv (Default Synthetic Dataset)"


def _run_workflow_on_source(uploaded_file) -> Optional[BatchWorkflowOutput]:
    workflow = SupportTriageWorkflow()
    if uploaded_file is not None:
        uploaded_file.seek(0)
        df, _ = workflow.input_agent.load_csv(uploaded_file)
        st.session_state["source_label"] = f"Uploaded: {uploaded_file.name}"
    else:
        df, _ = workflow.input_agent.load_csv(PRACTICE_CSV)
        st.session_state["source_label"] = "practice-data.csv (Default Synthetic Dataset)"

    batch = workflow.run_dataframe(df)
    st.session_state["batch_output"] = batch

    if not batch.schema_errors:
        batch.results_df.to_csv(WORKING_OUTPUT_CSV, index=False)
        batch.audit_log_df.to_csv(AUDIT_LOG_CSV, index=False)

    validation_df = run_validation_suite(
        practice_csv_path=PRACTICE_CSV,
        template_csv_path=VALIDATION_TEMPLATE_CSV,
        output_csv_path=VALIDATION_RESULTS_CSV,
    )
    st.session_state["validation_df"] = validation_df
    return batch


def main() -> None:
    _init_session_state()

    st.title("Agentic AI Support Triage System")
    st.caption(
        "Local 7-Stage Multi-Agent Support Triage Workflow | Synthetic Data & Mock Tools Only"
    )

    with st.sidebar:
        st.header("Workflow Controls")
        uploaded_file = st.file_uploader(
            "Upload Support Cases CSV",
            type=["csv"],
            help=(
                "Expected columns: case_id, intent, requested_action, role, expected_decision. "
                "Leave empty to process the default practice-data.csv."
            ),
        )
        run_clicked = st.button(
            "Run Workflow",
            type="primary",
            width="stretch",
        )

        st.divider()
        st.subheader("Pipeline Stages")
        st.markdown(
            "1. **Data Input Agent**\n"
            "2. **Input Validation Agent**\n"
            "3. **Intent Analysis Agent**\n"
            "4. **Decision-Making Agent**\n"
            "5. **Authorization Agent**\n"
            "6. **Mock Tool Execution Agent**\n"
            "7. **Output & Audit Agent**"
        )

        st.divider()
        st.subheader("Single-Case Sandbox")
        with st.form("single_case_form"):
            sc_id = st.text_input("case_id", value="CASE-TEST-01")
            sc_intent = st.text_input("intent", value="password reset")
            sc_action = st.text_input("requested_action", value="read ticket")
            sc_role = st.selectbox("role", options=["agent", "owner", "requester", "guest"])
            sc_expected = st.text_input("expected_decision", value="allow read")
            sc_submit = st.form_submit_button("Test Single Case", width="stretch")

    if run_clicked:
        with st.spinner("Executing 7-stage agentic triage workflow..."):
            _run_workflow_on_source(uploaded_file)

    if sc_submit:
        wf = SupportTriageWorkflow()
        rec = wf.input_agent.load_single_case(
            {
                "case_id": sc_id,
                "intent": sc_intent,
                "requested_action": sc_action,
                "role": sc_role,
                "expected_decision": sc_expected,
            }
        )
        single_res, single_audits = wf.process_case(rec, run_id="UI-SINGLE")
        st.info(
            f"**Single-Case Result ({single_res.case_id}):** "
            f"Decision = `{single_res.observed_decision}` | "
            f"Tool = `{single_res.tool_executed}` | "
            f"Status = `{single_res.execution_status}`"
        )
        with st.expander("View Single-Case Payload & Audit Trail", expanded=False):
            st.json(json.loads(single_res.mock_tool_response))
            st.dataframe(
                pd.DataFrame([entry.to_dict() for entry in single_audits]),
                width="stretch",
                hide_index=True,
            )

    batch: Optional[BatchWorkflowOutput] = st.session_state.get("batch_output")

    # Auto-load existing outputs or run once cleanly if user hasn't clicked yet
    if batch is None:
        st.info(
            "Click **Run Workflow** in the sidebar to process `practice-data.csv` or an uploaded CSV file."
        )
        if PRACTICE_CSV.exists():
            with st.expander("Preview Input Dataset (practice-data.csv)", expanded=False):
                preview_df = pd.read_csv(PRACTICE_CSV, dtype=str, keep_default_na=False)
                st.dataframe(preview_df, width="stretch", hide_index=True)
    else:
        st.caption(f"Active Dataset: **{st.session_state['source_label']}** | Run ID: `{batch.run_id}`")

        if batch.schema_errors:
            st.error("Schema validation failed: " + " | ".join(batch.schema_errors))
        else:
            summary = batch.summary
            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("Total Records Processed", summary["total"])
            col2.metric("Allowed Requests", summary["allow_read"])
            col3.metric("Approval-Required", summary["require_approval"])
            col4.metric("Denied Requests", summary["deny"])
            col5.metric("Invalid Records", summary["invalid"])

            st.subheader("Processed Data Table")
            results_df = batch.results_df
            st.dataframe(results_df, width="stretch", hide_index=True)

            st.subheader("Individual Case Decision Details")
            case_labels = [
                f"{row['case_id'] or '<MISSING_CASE_ID>'} (row {idx + 1})"
                for idx, row in results_df.iterrows()
            ]
            if case_labels:
                selected_idx = st.selectbox(
                    "Select a case to inspect stage-by-stage agent decisions",
                    options=range(len(case_labels)),
                    format_func=lambda i: case_labels[i],
                )
                selected_row = results_df.iloc[selected_idx]

                dcol1, dcol2, dcol3, dcol4 = st.columns(4)
                dcol1.markdown(f"**Case ID:** `{selected_row['case_id']}`")
                dcol2.markdown(f"**Observed Decision:** `{selected_row['observed_decision']}`")
                dcol3.markdown(f"**Expected Decision:** `{selected_row['expected_decision']}`")
                dcol4.markdown(f"**Decision Match:** `{selected_row['decision_match']}`")

                st.markdown(
                    f"""
                    <div class="stage-card">
                        <b>Validation:</b> {selected_row['validation_status']}
                        {f" — {selected_row['validation_errors']}" if selected_row['validation_errors'] else ""}<br/>
                        <b>Intent Analysis:</b> {selected_row['request_type']} | Category: <code>{selected_row['routing_category']}</code> | Risk: <code>{selected_row['risk_level']}</code><br/>
                        <b>Decision Rule:</b> <code>{selected_row['decision_rule']}</code> — {selected_row['decision_reason']}<br/>
                        <b>Authorization:</b> <code>{selected_row['authorization_status']}</code> ({selected_row['authorization_policy']})<br/>
                        <b>Mock Tool Executed:</b> <code>{selected_row['tool_executed']}</code> — Status: <code>{selected_row['execution_status']}</code>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                left_col, right_col = st.columns(2)
                with left_col:
                    st.markdown("**Mock Tool Output Payload**")
                    st.json(json.loads(selected_row["mock_tool_response"]))
                with right_col:
                    st.markdown("**Case Audit Trail**")
                    target_case_id = selected_row["case_id"] or "<MISSING_CASE_ID>"
                    case_audit = batch.audit_log_df[
                        batch.audit_log_df["case_id"] == target_case_id
                    ]
                    st.dataframe(case_audit, width="stretch", hide_index=True)

            st.subheader("Download Generated CSV Files")
            dl1, dl2, dl3 = st.columns(3)
            with dl1:
                st.download_button(
                    label="Download working-output.csv",
                    data=results_df.to_csv(index=False).encode("utf-8"),
                    file_name="working-output.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with dl2:
                st.download_button(
                    label="Download audit-log.csv",
                    data=batch.audit_log_df.to_csv(index=False).encode("utf-8"),
                    file_name="audit-log.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with dl3:
                val_df_for_dl = st.session_state.get("validation_df")
                if val_df_for_dl is not None:
                    st.download_button(
                        label="Download validation-results.csv",
                        data=val_df_for_dl.to_csv(index=False).encode("utf-8"),
                        file_name="validation-results.csv",
                        mime="text/csv",
                        width="stretch",
                    )

    st.divider()
    st.subheader("Validation Test Results")
    val_col1, val_col2 = st.columns([4, 1])
    with val_col2:
        if st.button("Re-run Validation Suite", width="stretch"):
            st.session_state["validation_df"] = run_validation_suite(
                practice_csv_path=PRACTICE_CSV,
                template_csv_path=VALIDATION_TEMPLATE_CSV,
                output_csv_path=VALIDATION_RESULTS_CSV,
            )
    with val_col1:
        st.caption(
            "Mandatory tests T01 (Normal input), T02 (Missing input), "
            "T03/T04 (Constraint violation), and T05 (24-record batch verification)."
        )

    validation_df = st.session_state.get("validation_df")
    if validation_df is not None:
        st.dataframe(validation_df, width="stretch", hide_index=True)
    else:
        st.info("Validation results have not been generated yet. Click **Run Workflow** or **Re-run Validation Suite**.")

    if DATA_DICTIONARY_CSV.exists():
        with st.expander("Data Dictionary Reference", expanded=False):
            dd_df = pd.read_csv(DATA_DICTIONARY_CSV, dtype=str, keep_default_na=False)
            st.dataframe(dd_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
