"""
Info Fetcher Agent - Fetch person info using Tavily Search API
"""

import logging
import os
from typing import Dict, Any
from tavily import TavilyClient  # type: ignore

logger = logging.getLogger(__name__)


class InfoFetcherAgent:
    """
    Fetch person information using Tavily Search API
    
    Searches for each target person with company context
    """
    
    def __init__(self):
        self.name = "InfoFetcherAgent"
        
        # Initialize Tavily client (user's API key is named TAVILY)
        tavily_api_key = os.getenv("TAVILY")
        if not tavily_api_key:
            logger.warning(f"[{self.name}] TAVILY API key not found in environment")
        
        self.tavily_client = TavilyClient(api_key=tavily_api_key)
    
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Search for each target person using Tavily
        
        Args:
            state: Must contain target_people and event_context
            
        Returns:
            Updated state with search_results dict
        """
        logger.info(f"[{self.name}] Fetching info for target people")
        
        target_people = state.get("target_people", [])
        event_context = state.get("event_context", {})
        company = event_context.get("company", "")
        
        if not target_people:
            logger.warning(f"[{self.name}] No target people to search")
            state["search_results"] = {}
            state["current_step"] = "search_complete"
            return state
        
        search_results = {}
        
        for person_name in target_people:
            try:
                # Build search query with company context for better results
                query = f"{person_name} {company} tech AI engineer"
                
                logger.info(f"[{self.name}] Searching for: {query}")
                
                # Tavily search with advanced answer
                response = self.tavily_client.search(
                    query=query,
                    max_results=5,
                    include_answer="advanced"  # Get comprehensive AI-generated answer
                )
                
                search_results[person_name] = response
                
                num_results = len(response.get("results", []))
                logger.info(f"[{self.name}] Found {num_results} results for {person_name}")
                
            except Exception as e:
                logger.error(f"[{self.name}] Search failed for {person_name}: {e}")
                search_results[person_name] = {"error": str(e)}
        
        state["search_results"] = search_results
        state["current_step"] = "search_complete"
        
        logger.info(f"[{self.name}] Completed searches for {len(target_people)} people")
        return state

