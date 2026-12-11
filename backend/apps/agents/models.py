"""
Persistent workflow runs and agent execution history.

The tenant is a denormalized, server-derived column (``claim.tenant``). It is
never accepted from an API caller: the claim is resolved through the existing
tenant/ownership permission first.
"""

import uuid

from django.db import models

from apps.tenants.managers import TenantManager


class WorkflowRun(models.Model):
    class Status(models.TextChoices):
        PENDING = "PENDING", "Pending"
        RUNNING = "RUNNING", "Running"
        PAUSED = "PAUSED", "Paused"
        COMPLETED = "COMPLETED", "Completed"
        FAILED = "FAILED", "Failed"
        ABORTED = "ABORTED", "Aborted"

    TERMINAL_STATUSES = (Status.COMPLETED, Status.FAILED, Status.ABORTED)

    execution_id = models.UUIDField(
        default=uuid.uuid4, unique=True, editable=False
    )
    tenant = models.ForeignKey(
        "tenants.Tenant",
        on_delete=models.CASCADE,
        related_name="workflow_runs",
        editable=False,
    )
    claim = models.ForeignKey(
        "claims.Claim",
        on_delete=models.CASCADE,
        related_name="workflow_runs",
    )
    created_by = models.ForeignKey(
        "accounts.User",
        on_delete=models.SET_NULL,
        related_name="workflow_runs",
        null=True,
        blank=True,
    )
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PENDING,
    )
    current_agent = models.CharField(max_length=64, blank=True, default="")
    trigger = models.CharField(max_length=32, blank=True, default="manual")
    iterations = models.PositiveIntegerField(default=0)
    max_iterations = models.PositiveIntegerField(default=20)
    input = models.JSONField(default=dict, blank=True)
    state = models.JSONField(default=dict, blank=True)
    result = models.JSONField(default=dict, blank=True)
    error_message = models.TextField(blank=True, default="")
    token_usage = models.JSONField(default=dict, blank=True)
    model_metadata = models.JSONField(default=dict, blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    objects = TenantManager()

    class Meta:
        ordering = ("-created_at",)
        indexes = [
            models.Index(
                fields=["tenant", "status"], name="agents_run_tenant_status_idx"
            ),
            models.Index(fields=["claim", "created_at"], name="agents_run_claim_idx"),
            models.Index(fields=["status", "updated_at"], name="agents_run_status_idx"),
        ]

    @property
    def thread_id(self):
        return str(self.execution_id)

    def __str__(self):
        return f"Workflow {self.execution_id} ({self.status})"


class AgentExecution(models.Model):
    class Status(models.TextChoices):
        PENDING = "PENDING", "Pending"
        RUNNING = "RUNNING", "Running"
        COMPLETED = "COMPLETED", "Completed"
        FAILED = "FAILED", "Failed"
        SKIPPED = "SKIPPED", "Skipped"

    run = models.ForeignKey(
        WorkflowRun, on_delete=models.CASCADE, related_name="executions"
    )
    agent = models.CharField(max_length=64)
    sequence = models.PositiveIntegerField()
    attempt = models.PositiveIntegerField(default=1)
    status = models.CharField(
        max_length=20, choices=Status.choices, default=Status.PENDING
    )
    input = models.JSONField(default=dict, blank=True)
    output = models.JSONField(default=dict, blank=True)
    error_message = models.CharField(max_length=500, blank=True, default="")
    model_name = models.CharField(max_length=255, blank=True, default="")
    token_usage = models.JSONField(default=dict, blank=True)
    latency_ms = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ("sequence", "attempt", "created_at")
        indexes = [
            models.Index(fields=["run", "agent"], name="agents_exec_run_agent_idx"),
        ]

    def __str__(self):
        return f"{self.agent} #{self.sequence} ({self.status})"
