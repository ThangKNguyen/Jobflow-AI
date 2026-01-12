"""
In-memory storage for tracking job search runs.
This is a simple implementation for the demo. In production,
this would be replaced with persistent storage (Supabase/Redis).
"""
import uuid
import logging
from typing import Dict, List, Optional, Literal
from datetime import datetime, UTC, timedelta
from threading import Lock

logger = logging.getLogger(__name__)

# Type aliases for clarity
RunStatus = Literal["queued", "fetching", "scraping", "scoring", "done", "error"]

# In-memory storage
RUNS: Dict[str, Dict] = {}
RUNS_LOCK = Lock()

# Configuration
MAX_RUNS = 100  # Prevent memory overflow
TTL_HOURS = 24  # Auto-cleanup after 24 hours


class RunStore:
    """Thread-safe in-memory storage for job search runs."""
    
    @staticmethod
    def create_run(
        track: str,
        target_role: str,
        work_mode: str,
        locations: List[str],
        top_n: int = 10,
        resume_text: Optional[str] = None
    ) -> str:
        """
        Create a new run and return its ID.
        
        Args:
            track: "intern" or "new_grad"
            target_role: Target job role (e.g., "ML Engineer")
            work_mode: Work mode preference ("remote", "hybrid", "on-site", "none")
            locations: List of preferred locations
            top_n: Number of top results to return
            resume_text: Optional resume text for personalization
            
        Returns:
            run_id: Unique identifier for this run
        """
        run_id = str(uuid.uuid4())[:8]  # Short UUID for readability
        
        with RUNS_LOCK:
            # Cleanup old runs if we're at capacity
            if len(RUNS) >= MAX_RUNS:
                RunStore._cleanup_old_runs()
            
            RUNS[run_id] = {
                "run_id": run_id,
                "status": "queued",
                "created_at": datetime.now(UTC).isoformat(),
                "updated_at": datetime.now(UTC).isoformat(),
                
                # Input preferences
                "preferences": {
                    "track": track,
                    "target_role": target_role,
                    "work_mode": work_mode,
                    "locations": locations,
                    "top_n": top_n,
                    "resume_text": resume_text,
                },
                
                # Progress tracking
                "progress": {
                    "fetched": 0,
                    "scraped": 0,
                    "shortlisted": 0,
                    "scored": 0,
                },
                
                # Results
                "results": None,
                "partials": [],  # Top 5 results so far (for status endpoint)
                "error": None,
            }
        
        logger.info(f"Created run {run_id} for {track}/{target_role}")
        return run_id
    
    @staticmethod
    def get_run(run_id: str) -> Optional[Dict]:
        """
        Retrieve run data by ID.
        
        Args:
            run_id: Run identifier
            
        Returns:
            Run data dict or None if not found
        """
        with RUNS_LOCK:
            return RUNS.get(run_id)
    
    @staticmethod
    def update_status(run_id: str, status: RunStatus) -> None:
        """
        Update the status of a run.
        
        Args:
            run_id: Run identifier
            status: New status
        """
        with RUNS_LOCK:
            if run_id in RUNS:
                RUNS[run_id]["status"] = status
                RUNS[run_id]["updated_at"] = datetime.now(UTC).isoformat()
                logger.info(f"Run {run_id} status: {status}")
    
    @staticmethod
    def update_progress(
        run_id: str,
        fetched: Optional[int] = None,
        scraped: Optional[int] = None,
        shortlisted: Optional[int] = None,
        scored: Optional[int] = None,
    ) -> None:
        """
        Update progress counters for a run.
        
        Args:
            run_id: Run identifier
            fetched: Number of jobs fetched (optional)
            scraped: Number of jobs scraped (optional)
            shortlisted: Number of jobs shortlisted (optional)
            scored: Number of jobs scored (optional)
        """
        with RUNS_LOCK:
            if run_id in RUNS:
                progress = RUNS[run_id]["progress"]
                if fetched is not None:
                    progress["fetched"] = fetched
                if scraped is not None:
                    progress["scraped"] = scraped
                if shortlisted is not None:
                    progress["shortlisted"] = shortlisted
                if scored is not None:
                    progress["scored"] = scored
                
                RUNS[run_id]["updated_at"] = datetime.now(UTC).isoformat()
    
    @staticmethod
    def update_partials(run_id: str, top_jobs: List[Dict]) -> None:
        """
        Update partial results (top N so far) for status endpoint.
        
        Args:
            run_id: Run identifier
            top_jobs: List of top scoring jobs so far (max 5)
        """
        with RUNS_LOCK:
            if run_id in RUNS:
                # Keep only top 5 for status endpoint
                RUNS[run_id]["partials"] = top_jobs[:5]
                RUNS[run_id]["updated_at"] = datetime.now(UTC).isoformat()
    
    @staticmethod
    def set_results(run_id: str, results: List[Dict]) -> None:
        """
        Set final results for a completed run.
        
        Args:
            run_id: Run identifier
            results: List of ranked job results
        """
        with RUNS_LOCK:
            if run_id in RUNS:
                RUNS[run_id]["results"] = results
                RUNS[run_id]["status"] = "done"
                RUNS[run_id]["updated_at"] = datetime.now(UTC).isoformat()
                logger.info(f"Run {run_id} completed with {len(results)} results")
    
    @staticmethod
    def set_error(run_id: str, error_message: str) -> None:
        """
        Mark a run as failed with an error message.
        
        Args:
            run_id: Run identifier
            error_message: Error description
        """
        with RUNS_LOCK:
            if run_id in RUNS:
                RUNS[run_id]["status"] = "error"
                RUNS[run_id]["error"] = error_message
                RUNS[run_id]["updated_at"] = datetime.now(UTC).isoformat()
                logger.error(f"Run {run_id} failed: {error_message}")
    
    @staticmethod
    def _cleanup_old_runs() -> None:
        """Remove runs older than TTL_HOURS (internal method, must hold lock)."""
        cutoff = datetime.now(UTC) - timedelta(hours=TTL_HOURS)
        to_delete = []
        
        for run_id, run_data in RUNS.items():
            created_at = datetime.fromisoformat(run_data["created_at"])
            if created_at < cutoff:
                to_delete.append(run_id)
        
        for run_id in to_delete:
            del RUNS[run_id]
            logger.info(f"Cleaned up old run {run_id}")
    
    @staticmethod
    def list_runs(limit: int = 20) -> List[Dict]:
        """
        List recent runs (for debugging/admin).
        
        Args:
            limit: Maximum number of runs to return
            
        Returns:
            List of run summaries (without full results)
        """
        with RUNS_LOCK:
            runs = list(RUNS.values())
            # Sort by created_at descending
            runs.sort(key=lambda r: r["created_at"], reverse=True)
            
            # Return lightweight summaries
            return [
                {
                    "run_id": r["run_id"],
                    "status": r["status"],
                    "created_at": r["created_at"],
                    "track": r["preferences"]["track"],
                    "target_role": r["preferences"]["target_role"],
                }
                for r in runs[:limit]
            ]

