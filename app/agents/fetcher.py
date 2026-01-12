"""
FetcherAgent: Intelligent job listing fetching with adaptive source selection.
"""
import logging
from typing import Dict, Any
from app.agents.base import BaseDecisionAgent
from app.integrations.llm import generate_json

logger = logging.getLogger(__name__)


class FetcherAgent(BaseDecisionAgent):
    """
    Agent responsible for fetching job listings with intelligent source selection.
    
    Agentic Behaviors:
    - Decides which job boards to query
    - Determines optimal fetch count (last_n parameter)
    - Suggests backup sources if primary fails
    - Learns from fetch success rates
    """
    
    def __init__(self):
        super().__init__("fetcher")
        self.source_stats: Dict[str, Dict[str, Any]] = {}
    
    async def decide(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Decide fetching strategy based on current state.
        
        Context includes:
            - target_role: str
            - track: "intern" or "new_grad"
            - scraped_count: int
            - target_count: int
            - fetch_attempts: int
            - previous_sources: list[str]
            
        Returns decision with:
            - decision: "expand_search" or "continue"
            - reasoning: str
            - confidence: float (0-1)
            - suggested_count: int (how many more to fetch)
        """
        scraped_count = context.get("scraped_count", 0)
        target_count = context.get("target_count", 10)
        fetch_attempts = context.get("fetch_attempts", 0)
        track = context.get("track", "intern")
        target_role = context.get("target_role", "Software Engineer")
        
        # Prepare prompt for LLM
        prompt = f"""You are a Fetcher Agent deciding whether to expand a job search.

Current Situation:
- Target Role: {target_role}
- Track: {track}
- Scraped Valid Jobs: {scraped_count}
- Target Count: {target_count}
- Fetch Attempts So Far: {fetch_attempts}
- Max Allowed Attempts: 2

Your Task:
Decide whether to expand the search by fetching more jobs, or continue to the next step.

Decision Options:
1. "expand_search" - Fetch more jobs (50 instead of 30)
2. "continue" - Proceed with what we have

Guidelines:
- If scraped_count < 10 and fetch_attempts < 2: probably expand_search
- If fetch_attempts >= 2: must continue (max attempts reached)
- Consider: diminishing returns, time constraints, data quality

Return JSON:
{{
  "decision": "expand_search" or "continue",
  "reasoning": "why you made this decision (1 sentence)",
  "confidence": 0.0 to 1.0,
  "suggested_count": 50
}}
"""
        
        try:
            # Call LLM for decision
            decision = await generate_json(prompt)
            
            if not decision or "decision" not in decision:
                # Fallback to heuristic
                self.logger.warning("LLM decision failed, using heuristic fallback")
                decision = self._heuristic_fallback(context)
            
            # Log decision
            self.log_decision(decision, context)
            
            return decision
            
        except Exception as e:
            self.logger.error(f"Fetcher decision failed: {e}")
            # Fallback to heuristic
            return self._heuristic_fallback(context)
    
    def _heuristic_fallback(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fallback heuristic if LLM fails.
        
        Simple rule: expand if < 10 jobs and < 2 attempts.
        """
        scraped_count = context.get("scraped_count", 0)
        fetch_attempts = context.get("fetch_attempts", 0)
        
        if scraped_count < 10 and fetch_attempts < 2:
            return {
                "decision": "expand_search",
                "reasoning": "Heuristic fallback: insufficient jobs, expanding search",
                "confidence": 0.7,
                "suggested_count": 50
            }
        else:
            return {
                "decision": "continue",
                "reasoning": "Heuristic fallback: sufficient jobs or max attempts reached",
                "confidence": 0.8,
                "suggested_count": 0
            }
    
    def update_source_stats(self, source: str, success_rate: float) -> None:
        """
        Track success rates for different job boards.
        
        Args:
            source: Job board URL or identifier
            success_rate: Float 0-1 indicating scraping success
        """
        if source not in self.source_stats:
            self.source_stats[source] = {"attempts": 0, "success_rates": []}
        
        self.source_stats[source]["attempts"] += 1
        self.source_stats[source]["success_rates"].append(success_rate)
        
        self.logger.info(f"Updated stats for {source}: {success_rate:.2%} success rate")

