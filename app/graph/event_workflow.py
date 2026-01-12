"""
Event Search Workflow
Multi-agent LangGraph workflow for finding tech events
"""

import logging
from typing import Dict, Any
from langgraph.graph import StateGraph, END
from app.graph.event_state import EventFlowState
from app.agents.event_fetcher import EventFetcherAgent
from app.agents.event_ranker import EventRankerAgent
from app.agents.event_formatter import EventFormatterAgent

logger = logging.getLogger(__name__)


# Initialize agents
event_fetcher = EventFetcherAgent()
event_ranker = EventRankerAgent()
event_formatter = EventFormatterAgent()


def fetch_events_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 1: Fetch and filter events
    """
    logger.info("📥 [Workflow] Node 1: Fetching events...")
    return event_fetcher.decide(state)


def rank_events_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 2: Rank events with LLM
    """
    logger.info("🎯 [Workflow] Node 2: Ranking events with Gemini...")
    return event_ranker.decide(state)


def format_events_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 3: Format events for output
    """
    logger.info("✨ [Workflow] Node 3: Formatting events...")
    return event_formatter.decide(state)


def should_rank(state: Dict[str, Any]) -> str:
    """
    Conditional edge: Should we rank, or skip to formatting?
    Skip ranking if there are no candidates or if fetch failed
    """
    current_step = state.get("current_step", "")
    candidate_events = state.get("candidate_events", [])
    
    if current_step in ["fetch_failed", "no_results"]:
        logger.info("⏩ [Workflow] Skipping ranking (no results or fetch failed)")
        return "format"
    
    if len(candidate_events) == 0:
        logger.info("⏩ [Workflow] Skipping ranking (no candidates)")
        return "format"
    
    logger.info("➡️ [Workflow] Proceeding to ranking")
    return "rank"


# Build the workflow graph
def build_event_workflow() -> StateGraph:
    """
    Build the event search workflow graph
    
    Workflow:
    1. Fetch events (filter by location or company)
    2. Rank events (LLM-powered relevance ranking) [conditional]
    3. Format events (user-friendly output)
    """
    workflow = StateGraph(dict)
    
    # Add nodes
    workflow.add_node("fetch", fetch_events_node)
    workflow.add_node("rank", rank_events_node)
    workflow.add_node("format", format_events_node)
    
    # Set entry point
    workflow.set_entry_point("fetch")
    
    # Add conditional edge from fetch to rank/format
    workflow.add_conditional_edges(
        "fetch",
        should_rank,
        {
            "rank": "rank",
            "format": "format"
        }
    )
    
    # Add edge from rank to format
    workflow.add_edge("rank", "format")
    
    # Add edge from format to END
    workflow.add_edge("format", END)
    
    return workflow


# Compile the workflow
logger.info("🔧 Compiling event search workflow...")
event_workflow_graph = build_event_workflow().compile()
logger.info("✅ Event search workflow compiled successfully")


async def run_event_workflow(
    query_type: str,
    search_term: str,
    user_query: str
) -> Dict[str, Any]:
    """
    Run the event search workflow
    
    Args:
        query_type: "location" or "company"
        search_term: Location or company name to search
        user_query: Original natural language query
        
    Returns:
        Final workflow state with formatted_output
    """
    from app.graph.event_state import create_event_initial_state
    
    logger.info(f"🚀 [Workflow] Starting event search: {query_type} = '{search_term}'")
    
    # Create initial state
    initial_state = create_event_initial_state(
        query_type=query_type,
        search_term=search_term,
        user_query=user_query
    )
    
    # Convert to dict for LangGraph
    state_dict = initial_state.model_dump()
    
    # Run workflow
    final_state = await event_workflow_graph.ainvoke(state_dict)
    
    logger.info(f"✅ [Workflow] Event search complete")
    return final_state

