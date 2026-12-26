# ADR 1: Ranking and gates are deterministic; the LLM is optional

**Context.** The PRD requires a hypothesis-testing agent, zero downstream blame, and a fallback
when the LLM is down.

**Decision.** Candidate generation, cohort scoring, gates and dossier assembly are plain code. An
LLM, when configured, may only pick among chambers already supported by evidence and write the
problem statement. An invalid or failed reply falls back to rules and marks the dossier DEGRADED.

**Consequences.** Runs are reproducible and testable without a key. The model cannot name an
inspection tool or invent a chamber. The agent is less flexible than a free tool-calling loop:
the LLM does not choose which tool to call next.
