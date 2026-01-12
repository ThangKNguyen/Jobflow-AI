"""
Person Research Workflow
Multi-agent LangGraph workflow for researching event hosts/speakers
"""

import logging
from typing import Dict, Any
from langgraph.graph import StateGraph, END
from app.agents.person_extractor import PersonExtractorAgent
from app.agents.info_fetcher import InfoFetcherAgent
from app.agents.credibility_checker import CredibilityCheckerAgent
from app.agents.info_formatter import InfoFormatterAgent

logger = logging.getLogger(__name__)


# Initialize agents
person_extractor = PersonExtractorAgent()
info_fetcher = InfoFetcherAgent()
credibility_checker = CredibilityCheckerAgent()
info_formatter = InfoFormatterAgent()


def extract_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 1: Extract person names from query
    """
    logger.info("📥 [PersonWorkflow] Node 1: Extracting person names...")
    return person_extractor.decide(state)


def fetch_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 2: Fetch info with Tavily Search
    """
    logger.info("🔍 [PersonWorkflow] Node 2: Fetching info with Tavily...")
    return info_fetcher.decide(state)


def validate_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 3: Validate credibility with Gemini
    """
    logger.info("✅ [PersonWorkflow] Node 3: Validating credibility...")
    return credibility_checker.decide(state)


def format_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 4: Format output for user
    """
    logger.info("✨ [PersonWorkflow] Node 4: Formatting output...")
    return info_formatter.decide(state)


def should_continue_after_extraction(state: Dict[str, Any]) -> str:
    """
    Conditional edge: Should we continue to fetch, or skip to format?
    Skip if extraction failed or no people to research
    """
    current_step = state.get("current_step", "")
    target_people = state.get("target_people", [])
    
    if current_step == "extraction_failed":
        logger.info("⏩ [PersonWorkflow] Skipping fetch (extraction failed)")
        return "format"
    
    if len(target_people) == 0:
        logger.info("⏩ [PersonWorkflow] Skipping fetch (no target people)")
        return "format"
    
    logger.info("➡️ [PersonWorkflow] Proceeding to fetch")
    return "fetch"


def build_person_workflow() -> StateGraph:
    """
    Build the person research workflow graph
    
    Workflow:
    1. Extract person names (from query + event context)
    2. Fetch info (Tavily Search) [conditional]
    3. Validate credibility (Gemini LLM)
    4. Format output (user-friendly text)
    """
    workflow = StateGraph(dict)
    
    # Add nodes
    workflow.add_node("extract", extract_node)
    workflow.add_node("fetch", fetch_node)
    workflow.add_node("validate", validate_node)
    workflow.add_node("format", format_node)
    
    # Define edges
    workflow.set_entry_point("extract")
    
    # Conditional: skip fetch if extraction failed
    workflow.add_conditional_edges(
        "extract",
        should_continue_after_extraction,
        {
            "fetch": "fetch",
            "format": "format"
        }
    )
    
    # Linear flow after fetch
    workflow.add_edge("fetch", "validate")
    workflow.add_edge("validate", "format")
    workflow.add_edge("format", END)
    
    return workflow.compile()


# Compile workflow at module load
person_workflow_graph = build_person_workflow()
logger.info("LangGraph person research workflow compiled successfully")


def run_person_workflow(
    user_query: str,
    event_context: Dict[str, Any]
) -> str:
    """
    Run person research workflow
    
    Args:
        user_query: User's question about event hosts/speakers
        event_context: Event data from storage (event_name, people_hosts, company, etc.)
        
    Returns:
        Formatted research results as string
    """
    logger.info(f"🚀 [PersonWorkflow] Starting person research")
    logger.info(f"📝 Query: {user_query[:100]}")
    logger.info(f"🎪 Event: {event_context.get('event_name', 'Unknown')}")
    
    # Initialize state
    initial_state = {
        "user_query": user_query,
        "event_context": event_context,
        "target_people": [],
        "search_results": {},
        "validated_info": {},
        "formatted_output": "",
        "current_step": "start",
        "error": ""
    }
    
    # Run workflow
    final_state = person_workflow_graph.invoke(initial_state)
    
    logger.info(f"✅ [PersonWorkflow] Person research complete")
    
    # Return formatted output or error
    output = final_state.get("formatted_output", "")
    error = final_state.get("error", "")
    
    if error and not output:
        return f"❌ Person research failed: {error}"
    
    return output or "❌ Person research completed but no results generated."

