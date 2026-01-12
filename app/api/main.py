"""
FastAPI server for JobFlow.
Provides REST API endpoints for async job search and ranking.
"""
import os
import asyncio
import logging
from typing import List, Optional, Literal
from datetime import datetime, UTC

from dotenv import load_dotenv 

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from app.store.runs import RunStore
from app.graph import run_workflow, create_initial_state

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="JobFlow API",
    description="AI-powered job search and ranking agent",
    version="1.0.0",
)

# CORS middleware (allow all origins for demo - restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Request/Response Models
# ============================================================================

class RunRequest(BaseModel):
    """Request model for starting a new job search run."""
    
    track: Literal["intern", "new_grad"] = Field(
        ...,
        description="Job track: internship or new grad positions"
    )
    target_role: str = Field(
        ...,
        min_length=1,
        description="Target role (e.g., 'ML Engineer', 'Frontend Developer')",
        examples=["ML Engineer", "Full-stack Developer", "Backend Engineer"]
    )
    work_mode: Literal["remote", "hybrid", "on-site", "none"] = Field(
        default="none",
        description="Work mode preference"
    )
    locations: List[str] = Field(
        default_factory=list,
        description="Preferred locations (empty = no preference)",
        examples=[["San Francisco", "Remote"], ["New York", "Boston"]]
    )
    top_n: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of top results to return"
    )
    resume_text: Optional[str] = Field(
        default=None,
        description="Optional resume text for personalized matching"
    )
    
    @field_validator("target_role")
    @classmethod
    def validate_target_role(cls, v: str) -> str:
        """Ensure target_role is not empty after stripping."""
        if not v.strip():
            raise ValueError("target_role cannot be empty")
        return v.strip()


class RunResponse(BaseModel):
    """Response model for run creation."""
    
    run_id: str = Field(..., description="Unique identifier for this run")
    status: str = Field(..., description="Initial status (typically 'queued')")
    message: str = Field(..., description="Human-readable message")


class ProgressInfo(BaseModel):
    """Progress information for a run."""
    
    fetched: int = Field(..., description="Number of jobs fetched from GitHub")
    scraped: int = Field(..., description="Number of jobs scraped successfully")
    shortlisted: int = Field(..., description="Number of jobs shortlisted")
    scored: int = Field(..., description="Number of jobs scored")


class PartialJob(BaseModel):
    """Partial job result for status endpoint."""
    
    company: str
    title: str
    score: int
    locations: List[str]


class StatusResponse(BaseModel):
    """Response model for run status check."""
    
    run_id: str
    status: str = Field(
        ...,
        description="Current status: queued, fetching, scraping, scoring, done, error"
    )
    progress: ProgressInfo
    partials: List[PartialJob] = Field(
        default_factory=list,
        description="Top 5 results so far (updated during scoring)"
    )
    error: Optional[str] = Field(
        default=None,
        description="Error message if status is 'error'"
    )
    created_at: str
    updated_at: str


class JobResult(BaseModel):
    """Full job result with scoring details."""
    
    company: str
    title: str
    locations: List[str]
    date_posted: Optional[str]
    apply_url: str
    score: int = Field(..., ge=0, le=100, description="Match score (0-100)")
    reasons: List[str] = Field(..., description="Why this job matches")
    tips: List[str] = Field(..., description="Resume improvement tips")
    ats_keywords: List[str] = Field(
        default_factory=list,
        description="Must-have keywords for ATS optimization"
    )
    preview: str = Field(
        ...,
        max_length=300,
        description="Job description preview (first 300 chars)"
    )


class ResultsResponse(BaseModel):
    """Response model for final results."""
    
    run_id: str
    jobs: List[JobResult]
    generated_at: str
    preferences: dict = Field(..., description="Original search preferences")


class HealthResponse(BaseModel):
    """Health check response."""
    
    status: str
    timestamp: str
    version: str


# ============================================================================
# Background Task Logic
# ============================================================================

async def run_job_search_pipeline(run_id: str) -> None:
    """
    Background task: Execute the full job search pipeline using LangGraph.
    
    This runs asynchronously after the user receives their run_id.
    The LangGraph workflow makes autonomous decisions during execution.
    
    Args:
        run_id: Unique identifier for this run
    """
    try:
        run_data = RunStore.get_run(run_id)
        if not run_data:
            logger.error(f"Run {run_id} not found in store")
            return
        
        prefs = run_data["preferences"]
        track = prefs["track"]
        target_role = prefs["target_role"]
        work_mode = prefs["work_mode"]
        locations = prefs["locations"]
        top_n = prefs["top_n"]
        resume_text = prefs["resume_text"]
        
        logger.info(f"Starting LangGraph workflow for run {run_id}: {track}/{target_role}")
        
        # ====================================================================
        # Execute LangGraph Workflow (with agentic decision-making)
        # ====================================================================
        
        # Create initial state
        initial_state = create_initial_state(
            target_role=target_role,
            track=track,
            work_mode=work_mode,
            locations=locations,
            top_n=top_n,
            resume_text=resume_text
        )
        
        # Run the workflow (this handles all steps with agentic decisions)
        final_state = await run_workflow(initial_state)
        
        # Update progress from final state
        RunStore.update_progress(
            run_id,
            fetched=final_state["fetched_count"],
            scraped=final_state["scraped_count"],
            shortlisted=final_state["shortlisted_count"],
            scored=final_state["scored_count"]
        )
        
        # Check if workflow completed successfully
        if final_state["status"] == "error":
            RunStore.set_error(run_id, final_state["error"] or "Workflow failed")
            return
        
        if not final_state["ranked_jobs"]:
            RunStore.set_error(run_id, "No jobs matched your criteria")
            return
        
        # Log agent decisions for visibility
        if final_state.get("decision_log"):
            logger.info(f"Run {run_id}: Agent made {len(final_state['decision_log'])} decisions:")
            for decision in final_state["decision_log"]:
                logger.info(f"  - {decision.get('node')}: {decision.get('decision', decision.get('action'))}")
        
        # ====================================================================
        # Format results and store
        # ====================================================================
        
        # Take top N results (already sorted by workflow)
        top_results = final_state["ranked_jobs"]
        
        # Format results for API response
        formatted_results = []
        for job in top_results:
            # Get job description preview (max 300 chars including "...")
            jd_text = job.get("jd_text", "")
            if len(jd_text) > 297:
                preview = jd_text[:297] + "..."
            else:
                preview = jd_text
            
            formatted_results.append({
                "company": job.get("company", "Unknown"),
                "title": job.get("title", "Unknown"),
                "locations": job.get("locations", []),
                "date_posted": job.get("date_posted"),
                "apply_url": job.get("apply_url", ""),
                "score": job.get("score", 0),
                "reasons": job.get("reasons", []),
                "tips": job.get("tips", []),
                "ats_keywords": job.get("ats_keywords", []),
                "preview": preview,
            })
        
        # Store final results
        RunStore.set_results(run_id, formatted_results)
        
        # Also update partials for status endpoint
        partials = [
            {
                "company": r["company"],
                "title": r["title"],
                "score": r["score"],
                "locations": r["locations"],
            }
            for r in formatted_results[:5]
        ]
        RunStore.update_partials(run_id, partials)
        
        logger.info(f"Run {run_id}: Pipeline completed successfully")
        
    except Exception as e:
        logger.exception(f"Run {run_id}: Pipeline failed with error")
        RunStore.set_error(run_id, str(e))


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "JobFlow API",
        "version": "1.0.0",
        "description": "AI-powered job search and ranking",
        "endpoints": {
            "health": "/health",
            "start_run": "POST /run",
            "check_status": "GET /status/{run_id}",
            "get_results": "GET /results/{run_id}",
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint.
    Returns server status and timestamp.
    """
    return HealthResponse(
        status="ok",
        timestamp=datetime.now(UTC).isoformat(),
        version="1.0.0"
    )


@app.post("/run", response_model=RunResponse, status_code=202, tags=["Job Search"])
async def start_run(request: RunRequest, background_tasks: BackgroundTasks):
    """
    Start a new job search run.
    
    This endpoint immediately returns a run_id. The actual job search
    runs in the background. Use the /status and /results endpoints
    to track progress and retrieve results.
    
    Returns:
        202 Accepted with run_id
    """
    try:
        # Create run in store
        run_id = RunStore.create_run(
            track=request.track,
            target_role=request.target_role,
            work_mode=request.work_mode,
            locations=request.locations,
            top_n=request.top_n,
            resume_text=request.resume_text,
        )
        
        # Schedule background task
        background_tasks.add_task(run_job_search_pipeline, run_id)
        
        logger.info(f"Created run {run_id}, starting background task")
        
        return RunResponse(
            run_id=run_id,
            status="queued",
            message=f"Job search started. Use /status/{run_id} to track progress."
        )
        
    except Exception as e:
        logger.exception("Failed to create run")
        raise HTTPException(status_code=500, detail=f"Failed to start run: {str(e)}")


@app.get("/status/{run_id}", response_model=StatusResponse, tags=["Job Search"])
async def get_status(run_id: str):
    """
    Check the status of a running job search.
    
    Returns current progress and top 5 partial results if available.
    
    Args:
        run_id: Unique identifier returned from POST /run
        
    Returns:
        Status information with progress counters
    """
    run_data = RunStore.get_run(run_id)
    
    if not run_data:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    
    # Convert partials to Pydantic models
    partials = [
        PartialJob(**p) for p in run_data.get("partials", [])
    ]
    
    return StatusResponse(
        run_id=run_data["run_id"],
        status=run_data["status"],
        progress=ProgressInfo(**run_data["progress"]),
        partials=partials,
        error=run_data.get("error"),
        created_at=run_data["created_at"],
        updated_at=run_data["updated_at"],
    )


@app.get("/results/{run_id}", response_model=ResultsResponse, tags=["Job Search"])
async def get_results(run_id: str):
    """
    Retrieve the final results of a completed job search.
    
    This endpoint returns the full ranked list of jobs with scores,
    reasons, tips, and ATS keywords.
    
    Args:
        run_id: Unique identifier returned from POST /run
        
    Returns:
        Complete results with top N ranked jobs
        
    Raises:
        404: Run not found
        425: Run not yet completed (use /status to check progress)
        500: Run failed with error
    """
    run_data = RunStore.get_run(run_id)
    
    if not run_data:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    
    status = run_data["status"]
    
    if status == "error":
        raise HTTPException(
            status_code=500,
            detail=f"Run failed: {run_data.get('error', 'Unknown error')}"
        )
    
    if status != "done":
        raise HTTPException(
            status_code=425,  # 425 Too Early
            detail=f"Run is still {status}. Use /status/{run_id} to track progress."
        )
    
    results = run_data.get("results")
    if not results:
        raise HTTPException(
            status_code=500,
            detail="Run completed but no results available"
        )
    
    # Convert results to Pydantic models with error handling
    try:
        job_results = [JobResult(**job) for job in results]
        
        return ResultsResponse(
            run_id=run_id,
            jobs=job_results,
            generated_at=run_data["updated_at"],
            preferences=run_data["preferences"],
        )
    except Exception as e:
        logger.exception(f"Failed to format results for run {run_id}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to format results: {str(e)}"
        )


@app.get("/runs", tags=["Admin"])
async def list_runs(limit: int = 20):
    """
    List recent runs (for debugging/monitoring).
    
    Args:
        limit: Maximum number of runs to return (default 20)
        
    Returns:
        List of run summaries
    """
    runs = RunStore.list_runs(limit=limit)
    return {
        "total": len(runs),
        "runs": runs
    }


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    port = int(os.getenv("PORT", "8000"))
    
    uvicorn.run(
        "app.api.main:app",
        host="0.0.0.0",
        port=port,
        reload=True,  # Enable auto-reload during development
        log_level="info"
    )

