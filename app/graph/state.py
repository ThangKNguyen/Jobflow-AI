"""
LangGraph state definition for JobFlow workflow (Phase 6: Agentic Edition).
"""
from typing import TypedDict, List, Dict, Optional, Literal, Any


class JobFlowState(TypedDict):
    """
    State that flows through the LangGraph workflow.
    
    This state is passed to each node and updated as the workflow progresses.
    Agents make decisions based on this state at various checkpoints.
    
    Phase 6 additions: career_insights from Advisor Agent
    """
    
    # Input parameters (from user request)
    target_role: str
    track: Literal["intern", "new_grad"]
    work_mode: str
    locations: List[str]
    top_n: int
    resume_text: Optional[str]
    
    # Intermediate data (populated by nodes)
    raw_listings: List[Dict]
    scraped_jobs: List[Dict]
    shortlisted_jobs: List[Dict]
    ranked_jobs: List[Dict]
    
    # Status tracking
    status: str
    error: Optional[str]
    
    # Agentic features (Phase 6)
    decision_log: List[Dict]  # Tracks all agent decisions with reasoning
    iteration_counts: Dict[str, int]  # Prevents infinite loops
    career_insights: Optional[Dict[str, Any]]  # Career advice from Advisor Agent
    
    # Progress metrics (for API status updates)
    fetched_count: int
    scraped_count: int
    shortlisted_count: int
    scored_count: int


def create_initial_state(
    target_role: str,
    track: Literal["intern", "new_grad"],
    work_mode: str,
    locations: List[str],
    top_n: int = 5,
    resume_text: Optional[str] = None
) -> JobFlowState:
    """
    Create an initial state for the workflow.
    
    Args:
        target_role: Target job role (e.g., "ML Engineer")
        track: Job track ("intern" or "new_grad")
        work_mode: Work mode preference
        locations: List of preferred locations
        top_n: Number of top results to return
        resume_text: Optional resume text for personalization
        
    Returns:
        Initial JobFlowState ready for workflow execution
    """
    return {
        "target_role": target_role,
        "track": track,
        "work_mode": work_mode,
        "locations": locations,
        "top_n": top_n,
        "resume_text": resume_text,
        "raw_listings": [],
        "scraped_jobs": [],
        "shortlisted_jobs": [],
        "ranked_jobs": [],
        "status": "initialized",
        "error": None,
        "decision_log": [],
        "iteration_counts": {
            "fetch_attempts": 0,
            "shortlist_attempts": 0
        },
        "career_insights": None,  # Phase 6: Added for Advisor Agent
        "fetched_count": 0,
        "scraped_count": 0,
        "shortlisted_count": 0,
        "scored_count": 0,
    }

