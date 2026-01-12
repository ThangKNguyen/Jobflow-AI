"""
Storage layer for JobFlow.
Currently in-memory, will be replaced with Supabase in future phases.
"""
from app.store.runs import RunStore, RUNS

__all__ = ["RunStore", "RUNS"]

