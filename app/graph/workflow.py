"""
LangGraph workflow compilation for JobFlow.
Defines the state graph with nodes and conditional edges for agentic decision-making.
"""
import logging
from langgraph.graph import StateGraph, END

from app.graph.state import JobFlowState
from app.graph.nodes import (
    fetch_listings_node,
    scrape_jobs_node,
    shortlist_jobs_node,
    score_jobs_node,
    assemble_results_node,
    check_scrape_quality,
    check_shortlist_quality,
)

logger = logging.getLogger(__name__)


def create_workflow() -> StateGraph:
    """
    Create and compile the JobFlow LangGraph workflow.
    
    Workflow structure:
    
    START → fetch → scrape → [DECISION: enough jobs?]
                          ↓ expand_search → fetch (loop)
                          ↓ continue → shortlist → [DECISION: good matches?]
                                                ↓ relax_criteria → shortlist (loop)
                                                ↓ score → assemble → END
    
    Returns:
        Compiled StateGraph ready for execution
    """
    # Initialize the state graph
    workflow = StateGraph(JobFlowState)
    
    # Add core workflow nodes
    workflow.add_node("fetch", fetch_listings_node)
    workflow.add_node("scrape", scrape_jobs_node)
    workflow.add_node("shortlist", shortlist_jobs_node)
    workflow.add_node("score", score_jobs_node)
    workflow.add_node("assemble", assemble_results_node)
    
    # Define workflow edges
    # Start → fetch (entry point)
    workflow.set_entry_point("fetch")
    
    # fetch → scrape (always)
    workflow.add_edge("fetch", "scrape")
    
    # scrape → [DECISION] (agentic decision point)
    # Check if we have enough scraped jobs
    workflow.add_conditional_edges(
        "scrape",
        check_scrape_quality,
        {
            "expand_search": "fetch",  # Loop back to fetch more jobs
            "continue": "shortlist"     # Proceed to shortlist
        }
    )
    
    # shortlist → [DECISION] (agentic decision point)
    # Check if we have enough shortlisted jobs
    workflow.add_conditional_edges(
        "shortlist",
        check_shortlist_quality,
        {
            "relax_criteria": "shortlist",  # Loop back to shortlist with relaxed rules
            "score": "score"                 # Proceed to scoring
        }
    )
    
    # score → assemble (always)
    workflow.add_edge("score", "assemble")
    
    # assemble → END (workflow complete)
    workflow.add_edge("assemble", END)
    
    # Compile the workflow
    compiled_workflow = workflow.compile()
    
    logger.info("LangGraph workflow compiled successfully")
    
    return compiled_workflow


# Create the compiled workflow instance
workflow = create_workflow()


async def run_workflow(initial_state: JobFlowState) -> JobFlowState:
    """
    Execute the workflow with an initial state (async for Phase 6 agent decisions).
    
    This is a convenience wrapper around workflow.ainvoke() that adds
    logging and error handling.
    
    Args:
        initial_state: Initial JobFlowState with user preferences
        
    Returns:
        Final JobFlowState after workflow execution
        
    Raises:
        Exception: If workflow execution fails
    """
    try:
        logger.info(f"Starting workflow execution for track={initial_state['track']}, "
                   f"role={initial_state['target_role']}")
        
        # Execute the workflow asynchronously (required for async decision functions)
        final_state = await workflow.ainvoke(initial_state)
        
        logger.info(f"Workflow execution completed. Status: {final_state['status']}")
        
        # Log decision summary
        if final_state.get("decision_log"):
            logger.info(f"Agent made {len(final_state['decision_log'])} decisions during execution:")
            for i, decision in enumerate(final_state["decision_log"], 1):
                logger.info(f"  {i}. {decision.get('node')}: {decision.get('decision', decision.get('action'))}")
        
        return final_state
        
    except Exception as e:
        logger.exception(f"Workflow execution failed: {e}")
        raise


# Export for easy importing
__all__ = ["workflow", "run_workflow", "create_workflow"]

