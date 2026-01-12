"""
Event Fetcher Agent
Agent 1: Loads and filters events from events.json
"""

import logging
from typing import Dict, Any
from app.utils.event_utils import (
    load_events_json,
    search_events_by_location,
    search_events_by_company,
    parse_event_date
)

logger = logging.getLogger(__name__)


class EventFetcherAgent:
    """
    Agent responsible for loading events and applying initial filters
    """
    
    def __init__(self):
        self.name = "EventFetcherAgent"
    
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Load and filter events based on query type
        
        Args:
            state: Current workflow state with query_type and search_term
            
        Returns:
            Updated state with candidate_events populated
        """
        query_type = state.get("query_type", "")
        search_term = state.get("search_term", "")
        
        logger.info(f"[{self.name}] Fetching events for {query_type}: '{search_term}'")
        
        try:
            # Load all events
            all_events = load_events_json()
            logger.info(f"[{self.name}] Loaded {len(all_events)} total events")
            
            # Filter based on query type
            if query_type == "location":
                filtered_events = search_events_by_location(all_events, search_term)
                logger.info(f"[{self.name}] Found {len(filtered_events)} events in '{search_term}'")
            
            elif query_type == "company":
                filtered_events = search_events_by_company(all_events, search_term)
                logger.info(f"[{self.name}] Found {len(filtered_events)} events for company '{search_term}'")
            
            else:
                logger.error(f"[{self.name}] Invalid query_type: {query_type}")
                state["error_message"] = f"Invalid query type: {query_type}"
                state["current_step"] = "fetch_failed"
                return state
            
            # Sort by date (upcoming first)
            filtered_events_sorted = sorted(
                filtered_events,
                key=lambda e: parse_event_date(e.get("date", ""))
            )
            
            # Limit to top 15 candidates for ranking stage
            candidate_events = filtered_events_sorted[:15]
            
            if len(candidate_events) == 0:
                logger.warning(f"[{self.name}] No events found matching criteria")
                state["error_message"] = f"No events found for {search_term}"
                state["current_step"] = "no_results"
            else:
                logger.info(f"[{self.name}] Returning {len(candidate_events)} candidate events")
                state["candidate_events"] = candidate_events
                state["current_step"] = "fetch_complete"
            
            return state
            
        except FileNotFoundError as e:
            logger.error(f"[{self.name}] Events file not found: {e}")
            state["error_message"] = "Events database not found"
            state["current_step"] = "fetch_failed"
            return state
        
        except Exception as e:
            logger.error(f"[{self.name}] Error fetching events: {e}")
            state["error_message"] = f"Error loading events: {str(e)}"
            state["current_step"] = "fetch_failed"
            return state

