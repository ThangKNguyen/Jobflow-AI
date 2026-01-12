"""
Fetch.ai uAgent wrapper for JobFlow.

The Coordinator uAgent is the outer shell that receives user requests via
Chat Protocol and executes the internal LangGraph workflow with agent decisions.

Two versions available:
- coordinator.py: Phase 6 version (simplified protocol)
- job_orchestrator.py: Local Agent Inspector version (official Chat Protocol)

Usage:
    # For Local Agent Inspector (recommended):
    python -m app.uagent.job_orchestrator
    
    # For Phase 6 testing:
    python -m app.uagent.coordinator
"""
from app.uagent.coordinator import create_coordinator_agent

__all__ = ["create_coordinator_agent"]

