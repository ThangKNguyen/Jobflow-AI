"""
Event Search State Management
Defines the state structure for the event search workflow
"""

from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field


class EventSearchRequest(BaseModel):
    """Request model for event search from ASI:One"""
    query_type: Literal["location", "company"] = Field(
        ..., 
        description="Type of search: location-based or company-based"
    )
    search_term: str = Field(
        ..., 
        description="The location or company name to search for"
    )
    user_query: str = Field(
        ..., 
        description="Original natural language query from user"
    )


class EventSearchResponse(BaseModel):
    """Response model for event search results"""
    success: bool = Field(..., description="Whether the search was successful")
    events_found: int = Field(..., description="Number of events found")
    formatted_output: str = Field(..., description="User-friendly formatted results")
    error_message: Optional[str] = Field(None, description="Error message if any")


class EventFlowState(BaseModel):
    """State for the event search workflow"""
    
    # Input parameters
    query_type: Literal["location", "company"] = Field(
        ..., 
        description="Type of search query"
    )
    search_term: str = Field(
        ..., 
        description="Search term (location or company name)"
    )
    user_query: str = Field(
        ..., 
        description="Original user query for context"
    )
    
    # Workflow state
    candidate_events: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Events filtered by Fetcher Agent"
    )
    ranked_events: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Top events ranked by Ranker Agent"
    )
    ranking_reasoning: str = Field(
        default="",
        description="Reasoning from LLM about ranking decisions"
    )
    formatted_output: str = Field(
        default="",
        description="Final formatted output for user"
    )
    
    # Error handling
    error_message: str = Field(
        default="",
        description="Error message if workflow fails"
    )
    current_step: str = Field(
        default="init",
        description="Current workflow step for debugging"
    )
    
    class Config:
        arbitrary_types_allowed = True


def create_event_initial_state(
    query_type: str,
    search_term: str,
    user_query: str
) -> EventFlowState:
    """
    Create initial state for event workflow
    
    Args:
        query_type: "location" or "company"
        search_term: The location or company to search for
        user_query: Original natural language query
        
    Returns:
        EventFlowState initialized for workflow
    """
    return EventFlowState(
        query_type=query_type,  # type: ignore
        search_term=search_term,
        user_query=user_query,
        candidate_events=[],
        ranked_events=[],
        ranking_reasoning="",
        formatted_output="",
        error_message="",
        current_step="init"
    )

