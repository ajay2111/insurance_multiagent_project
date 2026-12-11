"""Typed shared state for the LangGraph workflow."""

from datetime import datetime, timedelta
from typing import Any, TypedDict

from django.conf import settings
from django.utils import timezone

DEFAULT_PLAN = (
    "document",
    "rag",
    "fraud",
    "risk",
    "calculation",
    "decision",
)

TERMINAL_STATUSES = {"COMPLETED", "FAILED", "ABORTED"}


class WorkflowState(TypedDict, total=False):
    execution_id: str
    run_id: int
    tenant_id: str
    claim_id: int
    user_id: int | None
    trigger: str
    status: str
    next_agent: str
    current_agent: str
    plan: list[str]
    cursor: int
    iterations: int
    max_iterations: int
    started_at: str
    deadline_at: str
    completed_agents: list[str]
    errors: list[dict[str, Any]]
    warnings: list[str]
    document_analysis: dict[str, Any]
    rag_evidence: dict[str, Any]
    fraud_analysis: dict[str, Any]
    risk_assessment: dict[str, Any]
    calculations: dict[str, Any]
    decision: dict[str, Any]
    communication: dict[str, Any]
    approval_required: bool
    approval_reason: str
    approval: dict[str, Any]
    token_usage: dict[str, int]
    model_metadata: dict[str, Any]
    agent_attempts: dict[str, int]


def initial_state(
    run,
    *,
    timeout_seconds=None,
    max_iterations=None,
    trigger=None,
):
    now = timezone.now()
    if timeout_seconds is None:
        timeout_seconds = getattr(
            settings, "AGENT_WORKFLOW_TIMEOUT_SECONDS", 300
        )
    if max_iterations is None:
        max_iterations = getattr(settings, "AGENT_MAX_ITERATIONS", 20)

    return {
        "execution_id": str(run.execution_id),
        "run_id": run.id,
        "tenant_id": str(run.tenant_id),
        "claim_id": run.claim_id,
        "user_id": run.created_by_id,
        "trigger": trigger or run.trigger,
        "status": "PENDING",
        "next_agent": "supervisor",
        "current_agent": "",
        "plan": list(DEFAULT_PLAN),
        "cursor": 0,
        "iterations": 0,
        "max_iterations": int(max_iterations),
        "started_at": now.isoformat(),
        "deadline_at": (now + timedelta(seconds=timeout_seconds)).isoformat(),
        "completed_agents": [],
        "errors": [],
        "warnings": [],
        "document_analysis": {},
        "rag_evidence": {},
        "fraud_analysis": {},
        "risk_assessment": {},
        "calculations": {},
        "decision": {},
        "communication": {},
        "approval_required": False,
        "approval_reason": "",
        "approval": {},
        "token_usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
        "model_metadata": {},
        "agent_attempts": {},
    }


def deadline_exceeded(state, now=None):
    value = state.get("deadline_at")
    if not value:
        return False
    now = now or timezone.now()
    try:
        return now >= datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return False
