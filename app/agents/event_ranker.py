"""
Event Ranker Agent
Agent 2: Uses Gemini LLM to intelligently rank events
"""

import logging
import json
from typing import Dict, Any, List
from app.integrations.llm import configure_gemini
from app.prompts.events import RANK_EVENTS_PROMPT

logger = logging.getLogger(__name__)


class EventRankerAgent:
    """
    Agent responsible for ranking events using LLM intelligence
    """
    
    def __init__(self):
        self.name = "EventRankerAgent"
    
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Rank candidate events using Gemini LLM
        
        Args:
            state: Current workflow state with candidate_events
            
        Returns:
            Updated state with ranked_events (top 5) and reasoning
        """
        candidate_events = state.get("candidate_events", [])
        user_query = state.get("user_query", "")
        query_type = state.get("query_type", "")
        search_term = state.get("search_term", "")
        
        logger.info(f"[{self.name}] Ranking {len(candidate_events)} candidate events")
        
        # If no candidates, skip ranking
        if len(candidate_events) == 0:
            logger.warning(f"[{self.name}] No candidates to rank")
            state["ranked_events"] = []
            state["current_step"] = "rank_skipped"
            return state
        
        # If 5 or fewer candidates, return them all without LLM ranking
        if len(candidate_events) <= 5:
            logger.info(f"[{self.name}] Only {len(candidate_events)} candidates, returning all")
            state["ranked_events"] = candidate_events
            state["ranking_reasoning"] = "All matching events returned (5 or fewer found)"
            state["current_step"] = "rank_complete"
            return state
        
        try:
            # Prepare events for LLM (simplified data)
            events_for_llm = []
            for idx, event in enumerate(candidate_events):
                events_for_llm.append({
                    "index": idx,
                    "event_name": event.get("event_name", ""),
                    "company": event.get("company", ""),
                    "partner_companies": event.get("partner_companies", []),
                    "date": event.get("date", ""),
                    "location": event.get("location", ""),
                    "description": event.get("description", "")[:300]  # First 300 chars
                })
            
            # Build ranking prompt
            prompt = RANK_EVENTS_PROMPT.format(
                user_query=user_query,
                query_type=query_type,
                search_term=search_term,
                num_events=len(candidate_events),
                events_json=json.dumps(events_for_llm, indent=2)
            )
            
            logger.info(f"[{self.name}] Calling Gemini for intelligent ranking...")
            
            # Call Gemini directly (synchronous)
            if not configure_gemini():
                logger.warning(f"[{self.name}] Gemini not configured, using fallback")
                state["ranked_events"] = candidate_events[:5]
                state["ranking_reasoning"] = "Default ranking (Gemini not configured)"
                state["current_step"] = "rank_fallback"
                return state
            
            import google.generativeai as genai  # type: ignore
            
            model = genai.GenerativeModel(  # type: ignore
                'gemini-2.5-flash',
                generation_config={"response_mime_type": "application/json", "temperature": 0}
            )
            response = model.generate_content(prompt)
            ranking_result = json.loads(response.text)
            
            # Parse ranking result
            top_indices = ranking_result.get("top_event_indices", [])
            reasoning = ranking_result.get("reasoning", "Ranked by relevance")
            
            logger.info(f"[{self.name}] LLM ranked top indices: {top_indices}")
            logger.info(f"[{self.name}] Reasoning: {reasoning}")
            
            # Extract top 5 events based on indices
            ranked_events = []
            for idx in top_indices[:5]:  # Top 5 only
                if 0 <= idx < len(candidate_events):
                    ranked_events.append(candidate_events[idx])
            
            # Fallback: if LLM returned invalid indices, use first 5
            if len(ranked_events) == 0:
                logger.warning(f"[{self.name}] Invalid ranking indices, using first 5")
                ranked_events = candidate_events[:5]
                reasoning = "Default ranking by date (LLM ranking failed)"
            
            state["ranked_events"] = ranked_events
            state["ranking_reasoning"] = reasoning
            state["current_step"] = "rank_complete"
            
            logger.info(f"[{self.name}] Ranked {len(ranked_events)} events successfully")
            return state
            
        except Exception as e:
            logger.error(f"[{self.name}] Error ranking events with LLM: {e}")
            # Fallback: return first 5 candidates
            state["ranked_events"] = candidate_events[:5]
            state["ranking_reasoning"] = f"Default ranking (LLM error: {str(e)})"
            state["current_step"] = "rank_fallback"
            return state

