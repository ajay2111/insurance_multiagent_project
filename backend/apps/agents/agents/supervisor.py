"""Supervisor agent: plans, retries, escalates and terminates the workflow."""

from django.conf import settings

from apps.agents.state import deadline_exceeded

WORKERS = (
    "document",
    "rag",
    "fraud",
    "risk",
    "calculation",
    "decision",
    "communication",
)
CRITICAL_AGENTS = {"document", "calculation", "decision"}
APPROVAL_AGENT = "human_review"
END = ""


def _max_attempts():
    return max(int(getattr(settings, "AGENT_MAX_ATTEMPTS", 2)), 1)


def _pending_failure(state):
    completed = set(state.get("completed_agents") or [])
    for error in reversed(state.get("errors") or []):
        if error.get("resolved"):
            continue
        agent = error.get("agent")
        if agent in completed:
            continue
        return error
    return None


def _next_planned(state):
    completed = set(state.get("completed_agents") or [])
    for agent in state.get("plan") or WORKERS:
        if agent not in completed:
            return agent
    return None


class Supervisor:
    """Stateless router. The graph stores the decision in ``next_agent``."""

    name = "supervisor"

    def plan(self, state):
        errors = list(state.get("errors") or [])
        warnings = list(state.get("warnings") or [])
        completed = list(state.get("completed_agents") or [])
        attempts = dict(state.get("agent_attempts") or {})
        iterations = int(state.get("iterations") or 0) + 1
        max_iterations = int(
            state.get("max_iterations")
            or getattr(settings, "AGENT_MAX_ITERATIONS", 20)
        )

        def finish(status, next_agent=END):
            return {
                "status": status,
                "next_agent": next_agent,
                "iterations": iterations,
                "errors": errors,
                "warnings": warnings,
                "completed_agents": completed,
            }

        if deadline_exceeded(state):
            current = state.get("current_agent") or self.name
            errors.append(
                {
                    "agent": current,
                    "code": "workflow_timeout",
                    "attempt": attempts.get(current, 0),
                    "critical": True,
                }
            )
            return finish("FAILED")

        if iterations > max_iterations:
            errors.append(
                {
                    "agent": self.name,
                    "code": "max_iterations_exceeded",
                    "attempt": iterations,
                    "critical": True,
                }
            )
            return finish("FAILED")

        failure = _pending_failure(state)
        if failure is not None:
            agent = failure.get("agent")
            attempt = int(attempts.get(agent, 0))
            if attempt < _max_attempts() and agent in WORKERS:
                return finish("RUNNING", agent)

            # Give up on this agent: mark the failure resolved and move on.
            updated_errors = []
            for error in errors:
                if error is failure:
                    error = dict(error, resolved=True)
                updated_errors.append(error)
            errors = updated_errors
            if failure.get("critical") or agent in CRITICAL_AGENTS:
                return finish("FAILED")
            if agent not in completed:
                completed.append(agent)
            warnings.append(
                f"{agent} failed after {attempt} attempt(s); the workflow "
                "continued with reduced evidence."
            )

        next_agent = _next_planned({**state, "completed_agents": completed})
        if next_agent is None:
            return finish("COMPLETED")

        decision = state.get("decision") or {}
        if (
            next_agent == "communication"
            and decision.get("approval_required")
            and not state.get("approval")
        ):
            return finish("RUNNING", APPROVAL_AGENT)

        return finish("RUNNING", next_agent)
