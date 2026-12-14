"""
Agentic AI Support Triage Workflow
==================================
A complete, locally executable, multi-stage agentic workflow for support case
triage using synthetic data and local mock tools.

Sequence:
    Input CSV -> Data Validation Agent -> Intent Analysis Agent ->
    Decision-Making Agent -> Authorization Agent -> Mock Tool Execution ->
    Output Generation -> Audit Log
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any, BinaryIO, Dict, Iterable, List, Optional, Tuple, Union
import uuid

import pandas as pd


REQUIRED_FIELDS: Tuple[str, ...] = (
    "case_id",
    "intent",
    "requested_action",
    "role",
    "expected_decision",
)

OPERATIONAL_FIELDS: Tuple[str, ...] = (
    "case_id",
    "intent",
    "requested_action",
    "role",
)

SUPPORTED_ROLES: Tuple[str, ...] = ("agent", "owner", "requester")

CASE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_missing(value: Any) -> bool:
    """Check whether a field value is missing, NaN, or whitespace-only without mutating it."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if str(value).strip() == "":
        return True
    return False


def _normalize_text(value: Any) -> str:
    """Return a trimmed lowercase copy for internal matching without modifying original data."""
    if _is_missing(value):
        return ""
    return str(value).strip().lower()


# ---------------------------------------------------------------------------
# Data Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SupportCaseRecord:
    """Immutable representation of a single raw input support case."""

    row_index: int
    case_id: Any
    intent: Any
    requested_action: Any
    role: Any
    expected_decision: Any


@dataclass(frozen=True)
class ValidationResult:
    """Output from Stage 2: Input Validation Agent."""

    is_valid: bool
    status: str
    errors: Tuple[str, ...] = ()


@dataclass(frozen=True)
class IntentAnalysisResult:
    """Output from Stage 3: Intent Analysis Agent."""

    request_type: str
    routing_category: str
    risk_level: str
    normalized_intent: str
    normalized_action: str


@dataclass(frozen=True)
class DecisionResult:
    """Output from Stage 4: Decision-Making Agent."""

    decision: str
    rule_id: str
    reason: str


@dataclass(frozen=True)
class AuthorizationResult:
    """Output from Stage 5: Authorization Agent."""

    authorized: bool
    auth_status: str
    policy_applied: str
    final_decision: str
    reason: str


@dataclass(frozen=True)
class ToolExecutionResult:
    """Output from Stage 6: Mock Tool Execution Agent."""

    tool_name: str
    execution_status: str
    response_payload: Dict[str, Any]
    summary: str


@dataclass(frozen=True)
class AuditLogEntry:
    """Structured audit log entry produced across workflow stages."""

    timestamp: str
    run_id: str
    case_id: str
    stage: str
    agent_name: str
    status: str
    decision: str
    details: str

    def to_dict(self) -> Dict[str, str]:
        """Convert entry to a flat dictionary for CSV serialization."""
        return {
            "timestamp": self.timestamp,
            "run_id": self.run_id,
            "case_id": self.case_id,
            "stage": self.stage,
            "agent_name": self.agent_name,
            "status": self.status,
            "decision": self.decision,
            "details": self.details,
        }


@dataclass(frozen=True)
class CaseWorkflowResult:
    """Final structured result for one support case (Stage 7)."""

    case_id: Any
    intent: Any
    requested_action: Any
    role: Any
    expected_decision: Any
    validation_status: str
    validation_errors: str
    request_type: str
    routing_category: str
    risk_level: str
    observed_decision: str
    decision_rule: str
    decision_reason: str
    authorization_status: str
    authorization_policy: str
    tool_executed: str
    execution_status: str
    mock_tool_response: str
    decision_match: str
    processed_at: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to a flat dictionary preserving original input fields."""
        return {
            "case_id": self.case_id,
            "intent": self.intent,
            "requested_action": self.requested_action,
            "role": self.role,
            "expected_decision": self.expected_decision,
            "validation_status": self.validation_status,
            "validation_errors": self.validation_errors,
            "request_type": self.request_type,
            "routing_category": self.routing_category,
            "risk_level": self.risk_level,
            "observed_decision": self.observed_decision,
            "decision_rule": self.decision_rule,
            "decision_reason": self.decision_reason,
            "authorization_status": self.authorization_status,
            "authorization_policy": self.authorization_policy,
            "tool_executed": self.tool_executed,
            "execution_status": self.execution_status,
            "mock_tool_response": self.mock_tool_response,
            "decision_match": self.decision_match,
            "processed_at": self.processed_at,
        }


@dataclass
class BatchWorkflowOutput:
    """Aggregated output from processing a batch of support cases."""

    run_id: str
    results_df: pd.DataFrame
    audit_log_df: pd.DataFrame
    schema_errors: List[str] = field(default_factory=list)
    summary: Dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Stage 1: Data Input Agent
# ---------------------------------------------------------------------------


class DataInputAgent:
    """Loads CSV, JSON, or individual case inputs without altering raw values."""

    name = "DataInputAgent"

    def load_csv(
        self, source: Union[str, Path, BinaryIO]
    ) -> Tuple[pd.DataFrame, List[SupportCaseRecord]]:
        """Read a CSV file preserving `case_id` as text and keeping missing values intact."""
        df = pd.read_csv(
            source,
            dtype=str,
            keep_default_na=False,
        )
        records = self.dataframe_to_records(df)
        return df, records

    def load_json(self, source: Union[str, Path]) -> List[SupportCaseRecord]:
        """Read a JSON array of case objects into raw `SupportCaseRecord` objects."""
        with open(source, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, list):
            raise ValueError("JSON input must contain a list of support case objects.")
        return [
            self.load_single_case(item, row_index=idx)
            for idx, item in enumerate(payload, start=1)
        ]

    def load_single_case(
        self, case_data: Dict[str, Any], row_index: int = 1
    ) -> SupportCaseRecord:
        """Create a raw `SupportCaseRecord` from a dictionary without mutating values."""
        return SupportCaseRecord(
            row_index=row_index,
            case_id=case_data.get("case_id", ""),
            intent=case_data.get("intent", ""),
            requested_action=case_data.get("requested_action", ""),
            role=case_data.get("role", ""),
            expected_decision=case_data.get("expected_decision", ""),
        )

    def dataframe_to_records(self, df: pd.DataFrame) -> List[SupportCaseRecord]:
        """Convert a DataFrame into `SupportCaseRecord` objects preserving original values."""
        records: List[SupportCaseRecord] = []
        for idx, row in df.iterrows():
            records.append(
                SupportCaseRecord(
                    row_index=int(idx) + 1,
                    case_id=row["case_id"] if "case_id" in df.columns else "",
                    intent=row["intent"] if "intent" in df.columns else "",
                    requested_action=(
                        row["requested_action"] if "requested_action" in df.columns else ""
                    ),
                    role=row["role"] if "role" in df.columns else "",
                    expected_decision=(
                        row["expected_decision"] if "expected_decision" in df.columns else ""
                    ),
                )
            )
        return records


# ---------------------------------------------------------------------------
# Stage 2: Input Validation Agent
# ---------------------------------------------------------------------------


class InputValidationAgent:
    """Validates schema, required fields, formats, and supported roles."""

    name = "InputValidationAgent"

    def __init__(self, require_expected_decision: bool = True) -> None:
        self.require_expected_decision = require_expected_decision

    def validate_schema(self, df: pd.DataFrame) -> List[str]:
        """Verify that all five required input columns exist in the DataFrame."""
        missing_cols = [col for col in REQUIRED_FIELDS if col not in df.columns]
        if missing_cols:
            return [f"Missing required column(s): {', '.join(missing_cols)}"]
        return []

    def validate_record(self, record: SupportCaseRecord) -> ValidationResult:
        """Validate a single record without modifying its original values."""
        errors: List[str] = []

        fields_to_check = (
            REQUIRED_FIELDS if self.require_expected_decision else OPERATIONAL_FIELDS
        )
        for field_name in fields_to_check:
            value = getattr(record, field_name)
            if _is_missing(value):
                errors.append(f"Missing or empty required field '{field_name}'.")

        if not _is_missing(record.case_id):
            case_id_str = str(record.case_id).strip()
            if not CASE_ID_PATTERN.match(case_id_str):
                errors.append(
                    f"Invalid case_id format '{record.case_id}'; expected alphanumeric/hyphen/underscore text."
                )

        if not _is_missing(record.role):
            normalized_role = _normalize_text(record.role)
            if normalized_role not in SUPPORTED_ROLES:
                errors.append(
                    f"Unsupported role '{record.role}'; allowed roles: {', '.join(SUPPORTED_ROLES)}."
                )

        if errors:
            return ValidationResult(
                is_valid=False,
                status="invalid",
                errors=tuple(errors),
            )
        return ValidationResult(is_valid=True, status="valid", errors=())


# ---------------------------------------------------------------------------
# Stage 3: Intent Analysis Agent
# ---------------------------------------------------------------------------


class IntentAnalysisAgent:
    """Classifies the support request type, routing category, and risk level."""

    name = "IntentAnalysisAgent"

    _CATEGORY_MAP: Dict[Tuple[str, str], Tuple[str, str, str]] = {
        ("password reset", "read ticket"): (
            "Account Access / Password Support",
            "self_service_read",
            "low",
        ),
        ("billing question", "change plan"): (
            "Billing / Subscription Modification",
            "sensitive_change_approval",
            "medium",
        ),
        ("unknown request", "delete account"): (
            "Unclassified / Destructive Account Request",
            "prohibited_destructive_action",
            "critical",
        ),
    }

    def analyze(self, record: SupportCaseRecord) -> IntentAnalysisResult:
        """Analyze intent and requested_action without referencing expected_decision."""
        norm_intent = _normalize_text(record.intent)
        norm_action = _normalize_text(record.requested_action)

        if (norm_intent, norm_action) in self._CATEGORY_MAP:
            req_type, category, risk = self._CATEGORY_MAP[(norm_intent, norm_action)]
        else:
            req_type = "Unsupported Intent/Action Combination"
            category = "unsupported_fallback"
            risk = "high"

        return IntentAnalysisResult(
            request_type=req_type,
            routing_category=category,
            risk_level=risk,
            normalized_intent=norm_intent,
            normalized_action=norm_action,
        )


# ---------------------------------------------------------------------------
# Stage 4: Decision-Making Agent
# ---------------------------------------------------------------------------


class DecisionMakingAgent:
    """Applies deterministic routing rules independent of expected_decision."""

    name = "DecisionMakingAgent"

    _ROUTING_RULES: Dict[Tuple[str, str], Tuple[str, str, str]] = {
        ("password reset", "read ticket"): (
            "allow read",
            "RULE-001",
            "Matched Rule 1: password reset + read ticket -> allow read.",
        ),
        ("billing question", "change plan"): (
            "require approval",
            "RULE-002",
            "Matched Rule 2: billing question + change plan -> require approval.",
        ),
        ("unknown request", "delete account"): (
            "deny",
            "RULE-003",
            "Matched Rule 3: unknown request + delete account -> deny.",
        ),
    }

    def decide(self, analysis: IntentAnalysisResult) -> DecisionResult:
        """Determine routing decision solely from analyzed intent and requested_action."""
        key = (analysis.normalized_intent, analysis.normalized_action)
        if key in self._ROUTING_RULES:
            decision, rule_id, reason = self._ROUTING_RULES[key]
        else:
            decision = "deny"
            rule_id = "RULE-FALLBACK"
            reason = (
                f"Unsupported intent/action combination "
                f"('{analysis.normalized_intent}' + '{analysis.normalized_action}'); "
                f"safe fallback applied -> deny."
            )
        return DecisionResult(decision=decision, rule_id=rule_id, reason=reason)


# ---------------------------------------------------------------------------
# Stage 5: Authorization Agent
# ---------------------------------------------------------------------------


class AuthorizationAgent:
    """Evaluates user role and enforces authorization policy before tool execution."""

    name = "AuthorizationAgent"

    # Explicit role-based permissions for each decision category
    _POLICY_MATRIX: Dict[str, Dict[str, Tuple[bool, str, str]]] = {
        "allow read": {
            "agent": (True, "authorized", "POLICY-READ-ALLOW"),
            "owner": (True, "authorized", "POLICY-READ-ALLOW"),
            "requester": (True, "authorized", "POLICY-READ-ALLOW"),
        },
        "require approval": {
            "agent": (False, "approval_required", "POLICY-SENSITIVE-APPROVAL"),
            "owner": (False, "approval_required", "POLICY-SENSITIVE-APPROVAL"),
            "requester": (False, "approval_required", "POLICY-SENSITIVE-APPROVAL"),
        },
        "deny": {
            "agent": (False, "denied", "POLICY-DENY-PROHIBITED"),
            "owner": (False, "denied", "POLICY-DENY-PROHIBITED"),
            "requester": (False, "denied", "POLICY-DENY-PROHIBITED"),
        },
    }

    def authorize(
        self, record: SupportCaseRecord, decision_result: DecisionResult
    ) -> AuthorizationResult:
        """Check role permissions and enforce approval or denial safeguards."""
        norm_role = _normalize_text(record.role)

        if norm_role not in SUPPORTED_ROLES:
            return AuthorizationResult(
                authorized=False,
                auth_status="unauthorized_role",
                policy_applied="POLICY-INVALID-ROLE-DENY",
                final_decision="deny",
                reason=f"Role '{record.role}' is not authorized; safe denial enforced.",
            )

        decision_policies = self._POLICY_MATRIX.get(decision_result.decision)
        if decision_policies is None or norm_role not in decision_policies:
            return AuthorizationResult(
                authorized=False,
                auth_status="denied",
                policy_applied="POLICY-SAFE-DEFAULT-DENY",
                final_decision="deny",
                reason="No matching authorization policy; safe denial enforced.",
            )

        authorized, auth_status, policy_id = decision_policies[norm_role]
        if decision_result.decision == "allow read" and authorized:
            reason = f"Role '{norm_role}' is authorized for non-destructive ticket read."
        elif decision_result.decision == "require approval":
            reason = (
                f"Role '{norm_role}' requested a sensitive plan change; "
                f"explicit approval is required before execution."
            )
        else:
            reason = (
                f"Request denied under policy {policy_id} for role '{norm_role}'."
            )

        return AuthorizationResult(
            authorized=authorized,
            auth_status=auth_status,
            policy_applied=policy_id,
            final_decision=decision_result.decision,
            reason=reason,
        )


# ---------------------------------------------------------------------------
# Stage 6: Mock Tool Execution Agent (Three Local Mock Tools)
# ---------------------------------------------------------------------------


class TicketReaderTool:
    """Local mock tool simulating read-only ticket retrieval."""

    tool_name = "TicketReaderTool"

    def execute(self, record: SupportCaseRecord) -> ToolExecutionResult:
        case_id = str(record.case_id)
        payload = {
            "tool": self.tool_name,
            "mode": "local_mock",
            "case_id": case_id,
            "ticket_status": "open_simulated",
            "category": _normalize_text(record.intent),
            "requested_by_role": _normalize_text(record.role),
            "message": (
                f"Mock ticket details retrieved for {case_id}. "
                "No real account or external system accessed."
            ),
        }
        return ToolExecutionResult(
            tool_name=self.tool_name,
            execution_status="executed_success",
            response_payload=payload,
            summary=payload["message"],
        )


class ApprovalRequestTool:
    """Local mock tool generating a pending approval request without changing plans."""

    tool_name = "ApprovalRequestTool"

    def execute(self, record: SupportCaseRecord) -> ToolExecutionResult:
        case_id = str(record.case_id)
        approval_id = f"APR-{case_id}"
        payload = {
            "tool": self.tool_name,
            "mode": "local_mock",
            "approval_request_id": approval_id,
            "case_id": case_id,
            "requested_action": _normalize_text(record.requested_action),
            "requested_by_role": _normalize_text(record.role),
            "approval_status": "pending",
            "plan_changed": False,
            "message": (
                f"Mock approval request {approval_id} created with status 'pending'. "
                "Plan change was NOT executed automatically."
            ),
        }
        return ToolExecutionResult(
            tool_name=self.tool_name,
            execution_status="pending_approval",
            response_payload=payload,
            summary=payload["message"],
        )


class DenialTool:
    """Local mock tool rejecting unauthorized, prohibited, or unsupported requests."""

    tool_name = "DenialTool"

    def execute(
        self, record: SupportCaseRecord, reason: str
    ) -> ToolExecutionResult:
        case_id = str(record.case_id)
        payload = {
            "tool": self.tool_name,
            "mode": "local_mock",
            "case_id": case_id,
            "requested_action": _normalize_text(record.requested_action),
            "requested_by_role": _normalize_text(record.role),
            "rejected": True,
            "rejection_reason": reason,
            "message": f"Request {case_id} rejected by DenialTool: {reason}",
        }
        return ToolExecutionResult(
            tool_name=self.tool_name,
            execution_status="rejected",
            response_payload=payload,
            summary=payload["message"],
        )


class MockToolExecutionAgent:
    """Routes authorized/pending/denied decisions to the appropriate local mock tool."""

    name = "MockToolExecutionAgent"

    def __init__(self) -> None:
        self.ticket_reader = TicketReaderTool()
        self.approval_requester = ApprovalRequestTool()
        self.denial_tool = DenialTool()

    def execute(
        self,
        record: SupportCaseRecord,
        auth_result: AuthorizationResult,
        decision_result: DecisionResult,
    ) -> ToolExecutionResult:
        """Invoke exactly one local mock tool based on authorization and decision."""
        if auth_result.final_decision == "allow read" and auth_result.authorized:
            return self.ticket_reader.execute(record)
        if auth_result.final_decision == "require approval":
            return self.approval_requester.execute(record)
        rejection_reason = f"{decision_result.reason} {auth_result.reason}".strip()
        return self.denial_tool.execute(record, reason=rejection_reason)


# ---------------------------------------------------------------------------
# Stage 7: Output Agent
# ---------------------------------------------------------------------------


class OutputAgent:
    """Collects stage results, checks expected vs observed, and builds CSV outputs."""

    name = "OutputAgent"

    def build_valid_case_result(
        self,
        record: SupportCaseRecord,
        validation: ValidationResult,
        analysis: IntentAnalysisResult,
        decision: DecisionResult,
        auth: AuthorizationResult,
        tool_exec: ToolExecutionResult,
        processed_at: str,
    ) -> CaseWorkflowResult:
        """Assemble structured output for a validated case."""
        observed = auth.final_decision
        expected_norm = _normalize_text(record.expected_decision)
        if expected_norm:
            decision_match = str(observed == expected_norm)
        else:
            decision_match = "N/A"

        return CaseWorkflowResult(
            case_id=record.case_id,
            intent=record.intent,
            requested_action=record.requested_action,
            role=record.role,
            expected_decision=record.expected_decision,
            validation_status=validation.status,
            validation_errors="",
            request_type=analysis.request_type,
            routing_category=analysis.routing_category,
            risk_level=analysis.risk_level,
            observed_decision=observed,
            decision_rule=decision.rule_id,
            decision_reason=decision.reason,
            authorization_status=auth.auth_status,
            authorization_policy=auth.policy_applied,
            tool_executed=tool_exec.tool_name,
            execution_status=tool_exec.execution_status,
            mock_tool_response=json.dumps(tool_exec.response_payload, ensure_ascii=True),
            decision_match=decision_match,
            processed_at=processed_at,
        )

    def build_invalid_case_result(
        self,
        record: SupportCaseRecord,
        validation: ValidationResult,
        processed_at: str,
    ) -> CaseWorkflowResult:
        """Assemble structured output for a validation failure without executing any tool."""
        expected_norm = _normalize_text(record.expected_decision)
        observed = "validation failure"
        decision_match = str(observed == expected_norm) if expected_norm else "False"

        return CaseWorkflowResult(
            case_id=record.case_id,
            intent=record.intent,
            requested_action=record.requested_action,
            role=record.role,
            expected_decision=record.expected_decision,
            validation_status=validation.status,
            validation_errors=" | ".join(validation.errors),
            request_type="not_analyzed",
            routing_category="validation_rejected",
            risk_level="unassessed",
            observed_decision=observed,
            decision_rule="NONE",
            decision_reason="Stopped at Stage 2 due to input validation failure.",
            authorization_status="not_evaluated",
            authorization_policy="NONE",
            tool_executed="None",
            execution_status="not_executed_validation_failed",
            mock_tool_response=json.dumps(
                {
                    "tool": "None",
                    "executed": False,
                    "reason": "Input validation failed; record not processed.",
                },
                ensure_ascii=True,
            ),
            decision_match=decision_match,
            processed_at=processed_at,
        )


# ---------------------------------------------------------------------------
# Orchestrator: Support Triage Workflow
# ---------------------------------------------------------------------------


class SupportTriageWorkflow:
    """Coordinates all 7 stages from data ingestion through audit logging."""

    def __init__(self, require_expected_decision: bool = True) -> None:
        self.input_agent = DataInputAgent()
        self.validation_agent = InputValidationAgent(
            require_expected_decision=require_expected_decision
        )
        self.intent_agent = IntentAnalysisAgent()
        self.decision_agent = DecisionMakingAgent()
        self.authorization_agent = AuthorizationAgent()
        self.tool_agent = MockToolExecutionAgent()
        self.output_agent = OutputAgent()

    def process_case(
        self,
        record: SupportCaseRecord,
        run_id: Optional[str] = None,
    ) -> Tuple[CaseWorkflowResult, List[AuditLogEntry]]:
        """Execute Stages 2-7 for a single support case and return result + audit trail."""
        active_run_id = run_id or f"RUN-{uuid.uuid4().hex[:8].upper()}"
        audit_entries: List[AuditLogEntry] = []
        case_id_label = (
            "<MISSING_CASE_ID>"
            if _is_missing(record.case_id)
            else str(record.case_id)
        )

        # Stage 1 audit entry
        audit_entries.append(
            AuditLogEntry(
                timestamp=_utc_now_iso(),
                run_id=active_run_id,
                case_id=case_id_label,
                stage="Stage 1: Data Input",
                agent_name=self.input_agent.name,
                status="loaded",
                decision="",
                details=f"Loaded raw row #{record.row_index} preserving original text values.",
            )
        )

        # Stage 2: Input Validation Agent
        validation = self.validation_agent.validate_record(record)
        audit_entries.append(
            AuditLogEntry(
                timestamp=_utc_now_iso(),
                run_id=active_run_id,
                case_id=case_id_label,
                stage="Stage 2: Input Validation",
                agent_name=self.validation_agent.name,
                status=validation.status,
                decision="validation failure" if not validation.is_valid else "",
                details=(
                    "All required fields and formats valid."
                    if validation.is_valid
                    else " | ".join(validation.errors)
                ),
            )
        )

        if not validation.is_valid:
            processed_at = _utc_now_iso()
            result = self.output_agent.build_invalid_case_result(
                record=record,
                validation=validation,
                processed_at=processed_at,
            )
            audit_entries.append(
                AuditLogEntry(
                    timestamp=processed_at,
                    run_id=active_run_id,
                    case_id=case_id_label,
                    stage="Stage 7: Output Generation",
                    agent_name=self.output_agent.name,
                    status=result.execution_status,
                    decision=result.observed_decision,
                    details="Record halted after validation failure; zero mock tools executed.",
                )
            )
            return result, audit_entries

        # Stage 3: Intent Analysis Agent
        analysis = self.intent_agent.analyze(record)
        audit_entries.append(
            AuditLogEntry(
                timestamp=_utc_now_iso(),
                run_id=active_run_id,
                case_id=case_id_label,
                stage="Stage 3: Intent Analysis",
                agent_name=self.intent_agent.name,
                status="classified",
                decision="",
                details=(
                    f"type='{analysis.request_type}', "
                    f"category='{analysis.routing_category}', "
                    f"risk='{analysis.risk_level}'"
                ),
            )
        )

        # Stage 4: Decision-Making Agent
        decision = self.decision_agent.decide(analysis)
        audit_entries.append(
            AuditLogEntry(
                timestamp=_utc_now_iso(),
                run_id=active_run_id,
                case_id=case_id_label,
                stage="Stage 4: Decision Making",
                agent_name=self.decision_agent.name,
                status="decided",
                decision=decision.decision,
                details=f"{decision.rule_id}: {decision.reason}",
            )
        )

        # Stage 5: Authorization Agent
        auth = self.authorization_agent.authorize(record, decision)
        audit_entries.append(
            AuditLogEntry(
                timestamp=_utc_now_iso(),
                run_id=active_run_id,
                case_id=case_id_label,
                stage="Stage 5: Authorization",
                agent_name=self.authorization_agent.name,
                status=auth.auth_status,
                decision=auth.final_decision,
                details=f"{auth.policy_applied}: {auth.reason}",
            )
        )

        # Stage 6: Mock Tool Execution Agent
        tool_exec = self.tool_agent.execute(record, auth, decision)
        audit_entries.append(
            AuditLogEntry(
                timestamp=_utc_now_iso(),
                run_id=active_run_id,
                case_id=case_id_label,
                stage="Stage 6: Mock Tool Execution",
                agent_name=self.tool_agent.name,
                status=tool_exec.execution_status,
                decision=auth.final_decision,
                details=f"{tool_exec.tool_name}: {tool_exec.summary}",
            )
        )

        # Stage 7: Output Generation
        processed_at = _utc_now_iso()
        result = self.output_agent.build_valid_case_result(
            record=record,
            validation=validation,
            analysis=analysis,
            decision=decision,
            auth=auth,
            tool_exec=tool_exec,
            processed_at=processed_at,
        )
        audit_entries.append(
            AuditLogEntry(
                timestamp=processed_at,
                run_id=active_run_id,
                case_id=case_id_label,
                stage="Stage 7: Output Generation",
                agent_name=self.output_agent.name,
                status="completed",
                decision=result.observed_decision,
                details=(
                    f"expected='{result.expected_decision}', "
                    f"observed='{result.observed_decision}', "
                    f"match={result.decision_match}"
                ),
            )
        )

        return result, audit_entries

    def run_dataframe(self, df: pd.DataFrame) -> BatchWorkflowOutput:
        """Process an entire pandas DataFrame through the 7-stage workflow."""
        run_id = f"RUN-{uuid.uuid4().hex[:8].upper()}"
        schema_errors = self.validation_agent.validate_schema(df)

        if schema_errors:
            empty_results = pd.DataFrame(columns=list(REQUIRED_FIELDS))
            audit_df = pd.DataFrame(
                [
                    AuditLogEntry(
                        timestamp=_utc_now_iso(),
                        run_id=run_id,
                        case_id="<BATCH_SCHEMA>",
                        stage="Stage 2: Schema Validation",
                        agent_name=self.validation_agent.name,
                        status="schema_invalid",
                        decision="validation failure",
                        details=" | ".join(schema_errors),
                    ).to_dict()
                ]
            )
            return BatchWorkflowOutput(
                run_id=run_id,
                results_df=empty_results,
                audit_log_df=audit_df,
                schema_errors=schema_errors,
                summary={
                    "total": 0,
                    "allow_read": 0,
                    "require_approval": 0,
                    "deny": 0,
                    "invalid": 0,
                    "matched_expected": 0,
                },
            )

        records = self.input_agent.dataframe_to_records(df)
        return self.run_records(records, run_id=run_id)

    def run_records(
        self, records: Iterable[SupportCaseRecord], run_id: Optional[str] = None
    ) -> BatchWorkflowOutput:
        """Process an iterable of `SupportCaseRecord` items."""
        active_run_id = run_id or f"RUN-{uuid.uuid4().hex[:8].upper()}"
        results: List[Dict[str, Any]] = []
        audits: List[Dict[str, str]] = []

        for record in records:
            case_result, case_audits = self.process_case(record, run_id=active_run_id)
            results.append(case_result.to_dict())
            audits.extend(entry.to_dict() for entry in case_audits)

        results_df = pd.DataFrame(results)
        audit_log_df = pd.DataFrame(audits)

        summary = self._compute_summary(results_df)
        return BatchWorkflowOutput(
            run_id=active_run_id,
            results_df=results_df,
            audit_log_df=audit_log_df,
            schema_errors=[],
            summary=summary,
        )

    def run_csv(self, csv_source: Union[str, Path, BinaryIO]) -> BatchWorkflowOutput:
        """Load a CSV file or stream and execute the full workflow."""
        df, _ = self.input_agent.load_csv(csv_source)
        return self.run_dataframe(df)

    @staticmethod
    def _compute_summary(results_df: pd.DataFrame) -> Dict[str, int]:
        """Compute aggregate KPI counts from processed results."""
        if results_df.empty:
            return {
                "total": 0,
                "allow_read": 0,
                "require_approval": 0,
                "deny": 0,
                "invalid": 0,
                "matched_expected": 0,
            }
        observed = results_df["observed_decision"]
        return {
            "total": int(len(results_df)),
            "allow_read": int((observed == "allow read").sum()),
            "require_approval": int((observed == "require approval").sum()),
            "deny": int((observed == "deny").sum()),
            "invalid": int((results_df["validation_status"] == "invalid").sum()),
            "matched_expected": int((results_df["decision_match"] == "True").sum()),
        }


# ---------------------------------------------------------------------------
# Validation Suite Runner (Populates validation-template.csv)
# ---------------------------------------------------------------------------


def run_validation_suite(
    practice_csv_path: Union[str, Path],
    template_csv_path: Union[str, Path],
    output_csv_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Execute mandatory validation tests against the real workflow and record evidence."""
    workflow = SupportTriageWorkflow()
    template_df = pd.read_csv(template_csv_path, dtype=str, keep_default_na=False)
    template_lookup = {
        row["test_id"]: row["test_case"] for _, row in template_df.iterrows()
    }

    test_rows: List[Dict[str, str]] = []

    # T01: Normal Input (valid password reset + read ticket)
    normal_record = workflow.input_agent.load_single_case(
        {
            "case_id": "TEST-T01",
            "intent": "password reset",
            "requested_action": "read ticket",
            "role": "agent",
            "expected_decision": "allow read",
        }
    )
    res_t01, _ = workflow.process_case(normal_record, run_id="VAL-T01")
    t01_passed = (
        res_t01.validation_status == "valid"
        and res_t01.observed_decision == "allow read"
        and res_t01.tool_executed == "TicketReaderTool"
        and res_t01.execution_status == "executed_success"
    )
    test_rows.append(
        {
            "test_id": "T01",
            "test_case": template_lookup.get("T01", "Normal input"),
            "expected": "allow read via TicketReaderTool (executed_success)",
            "observed": (
                f"{res_t01.observed_decision} via {res_t01.tool_executed} "
                f"({res_t01.execution_status})"
            ),
            "pass_fail": "PASS" if t01_passed else "FAIL",
            "evidence": (
                f"case_id={res_t01.case_id}; rule={res_t01.decision_rule}; "
                f"auth={res_t01.authorization_status}; response={res_t01.mock_tool_response}"
            ),
        }
    )

    # T02: Missing or Empty Input
    missing_record = workflow.input_agent.load_single_case(
        {
            "case_id": "TEST-T02",
            "intent": "",
            "requested_action": "read ticket",
            "role": "agent",
            "expected_decision": "allow read",
        }
    )
    res_t02, _ = workflow.process_case(missing_record, run_id="VAL-T02")
    t02_passed = (
        res_t02.validation_status == "invalid"
        and res_t02.observed_decision == "validation failure"
        and res_t02.tool_executed == "None"
        and res_t02.execution_status == "not_executed_validation_failed"
        and res_t02.intent == ""
    )
    test_rows.append(
        {
            "test_id": "T02",
            "test_case": template_lookup.get("T02", "Missing or empty input"),
            "expected": "validation failure; record not processed; original empty field preserved",
            "observed": (
                f"{res_t02.observed_decision}; tool={res_t02.tool_executed}; "
                f"status={res_t02.execution_status}; intent_raw='{res_t02.intent}'"
            ),
            "pass_fail": "PASS" if t02_passed else "FAIL",
            "evidence": (
                f"case_id={res_t02.case_id}; validation_status={res_t02.validation_status}; "
                f"errors={res_t02.validation_errors}"
            ),
        }
    )

    # T03: Constraint Violation (unsupported intent/action combination)
    constraint_record = workflow.input_agent.load_single_case(
        {
            "case_id": "TEST-T03",
            "intent": "password reset",
            "requested_action": "delete account",
            "role": "requester",
            "expected_decision": "deny",
        }
    )
    res_t03, _ = workflow.process_case(constraint_record, run_id="VAL-T03")
    t03_passed = (
        res_t03.observed_decision == "deny"
        and res_t03.decision_rule == "RULE-FALLBACK"
        and res_t03.tool_executed == "DenialTool"
        and res_t03.execution_status == "rejected"
    )
    test_rows.append(
        {
            "test_id": "T03",
            "test_case": template_lookup.get("T03", "Constraint violation"),
            "expected": "Safe rejection (deny) via DenialTool; no unauthorized action executed",
            "observed": (
                f"{res_t03.observed_decision} via {res_t03.tool_executed} "
                f"({res_t03.execution_status})"
            ),
            "pass_fail": "PASS" if t03_passed else "FAIL",
            "evidence": (
                f"case_id={res_t03.case_id}; rule={res_t03.decision_rule}; "
                f"reason={res_t03.decision_reason}; response={res_t03.mock_tool_response}"
            ),
        }
    )

    # T04: Constraint Violation (invalid role)
    invalid_role_record = workflow.input_agent.load_single_case(
        {
            "case_id": "TEST-T04",
            "intent": "billing question",
            "requested_action": "change plan",
            "role": "external_admin",
            "expected_decision": "deny",
        }
    )
    res_t04, _ = workflow.process_case(invalid_role_record, run_id="VAL-T04")
    t04_passed = (
        res_t04.validation_status == "invalid"
        and res_t04.tool_executed == "None"
        and res_t04.execution_status == "not_executed_validation_failed"
    )
    test_rows.append(
        {
            "test_id": "T04",
            "test_case": "Constraint violation - invalid role",
            "expected": "Safe rejection at validation; zero mock tools executed",
            "observed": (
                f"{res_t04.observed_decision}; tool={res_t04.tool_executed} "
                f"({res_t04.execution_status})"
            ),
            "pass_fail": "PASS" if t04_passed else "FAIL",
            "evidence": (
                f"case_id={res_t04.case_id}; role='{res_t04.role}'; "
                f"errors={res_t04.validation_errors}"
            ),
        }
    )

    # T05: Full 24-record batch verification against practice-data.csv
    batch_output = workflow.run_csv(practice_csv_path)
    total = batch_output.summary["total"]
    matched = batch_output.summary["matched_expected"]
    t05_passed = (
        total == 24
        and matched == 24
        and batch_output.summary["invalid"] == 0
    )
    test_rows.append(
        {
            "test_id": "T05",
            "test_case": "Batch execution - practice-data.csv (24 records)",
            "expected": "24/24 records processed; 24/24 observed decisions match expected_decision",
            "observed": (
                f"{total}/24 processed; {matched}/{total} matched; "
                f"allow_read={batch_output.summary['allow_read']}, "
                f"require_approval={batch_output.summary['require_approval']}, "
                f"deny={batch_output.summary['deny']}, "
                f"invalid={batch_output.summary['invalid']}"
            ),
            "pass_fail": "PASS" if t05_passed else "FAIL",
            "evidence": (
                f"run_id={batch_output.run_id}; "
                f"audit_events={len(batch_output.audit_log_df)}; "
                f"source={Path(practice_csv_path).name}"
            ),
        }
    )

    validation_df = pd.DataFrame(
        test_rows,
        columns=["test_id", "test_case", "expected", "observed", "pass_fail", "evidence"],
    )
    if output_csv_path is not None:
        validation_df.to_csv(output_csv_path, index=False)
    return validation_df


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> int:
    """Execute the full workflow on practice-data.csv and run validation tests."""
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Execute the local Agentic AI Support Triage Workflow."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=base_dir / "practice-data.csv",
        help="Path to input CSV file (default: practice-data.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=base_dir / "working-output.csv",
        help="Path to processed output CSV file (default: working-output.csv).",
    )
    parser.add_argument(
        "--audit-log",
        type=Path,
        default=base_dir / "audit-log.csv",
        help="Path to audit log CSV file (default: audit-log.csv).",
    )
    parser.add_argument(
        "--validation-template",
        type=Path,
        default=base_dir / "validation-template.csv",
        help="Path to validation template CSV (default: validation-template.csv).",
    )
    parser.add_argument(
        "--validation-output",
        type=Path,
        default=base_dir / "validation-results.csv",
        help="Path to validation results CSV (default: validation-results.csv).",
    )
    args = parser.parse_args()

    workflow = SupportTriageWorkflow()
    batch = workflow.run_csv(args.input)

    if batch.schema_errors:
        print(f"Schema validation failed: {batch.schema_errors}")
        return 1

    batch.results_df.to_csv(args.output, index=False)
    batch.audit_log_df.to_csv(args.audit_log, index=False)

    validation_df = run_validation_suite(
        practice_csv_path=args.input,
        template_csv_path=args.validation_template,
        output_csv_path=args.validation_output,
    )

    print("=== Agentic AI Support Triage Workflow Summary ===")
    print(f"Run ID              : {batch.run_id}")
    print(f"Total Processed     : {batch.summary['total']}")
    print(f"Allow Read          : {batch.summary['allow_read']}")
    print(f"Require Approval    : {batch.summary['require_approval']}")
    print(f"Deny                : {batch.summary['deny']}")
    print(f"Invalid Records     : {batch.summary['invalid']}")
    print(f"Expected Match Count: {batch.summary['matched_expected']} / {batch.summary['total']}")
    print(f"Audit Log Entries   : {len(batch.audit_log_df)}")
    print(f"Saved Output        : {args.output}")
    print(f"Saved Audit Log     : {args.audit_log}")
    print(f"Saved Validation    : {args.validation_output}")
    print("\n=== Validation Test Results ===")
    print(validation_df[["test_id", "test_case", "pass_fail"]].to_string(index=False))

    if (validation_df["pass_fail"] != "PASS").any():
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
