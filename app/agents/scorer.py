"""
ScorerAgent: Intelligent scoring strategy selection and execution.
"""
import logging
from typing import Dict, Any
from app.agents.base import BaseDecisionAgent

logger = logging.getLogger(__name__)


class ScorerAgent(BaseDecisionAgent):
    """
    Agent responsible for job scoring with dynamic strategy selection.
    
    Agentic Behaviors:
    - Decides optimal scoring strategy (LLM, heuristic, hybrid)
    - Adjusts scoring weights based on dataset characteristics
    - Provides reasoning for scoring decisions
    
    Note: For Phase 6, we always use LLM scoring. Can enhance later.
    """
    
    def __init__(self):
        super().__init__("scorer")
    
    async def decide(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Decide scoring strategy.
        
        Context includes:
            - shortlisted_count: int
            - target_role: str
            - has_resume: bool
            
        Returns decision with:
            - strategy: "llm" or "heuristic" or "hybrid"
            - reasoning: str
            - confidence: float (0-1)
        """
        shortlisted_count = context.get("shortlisted_count", 0)
        target_role = context.get("target_role", "Software Engineer")
        has_resume = context.get("has_resume", False)
        
        # For Phase 6, always use LLM scoring (simple decision)
        decision = {
            "decision": "use_llm_scoring",
            "strategy": "llm",
            "reasoning": f"Using LLM for {shortlisted_count} jobs to provide personalized scoring",
            "confidence": 0.9,
            "metadata": {
                "shortlisted_count": shortlisted_count,
                "has_resume": has_resume
            }
        }
        
        self.log_decision(decision, context)
        return decision
    
    def analyze_score_distribution(self, scored_jobs: list[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Analyze the distribution of scores to provide insights.
        
        Args:
            scored_jobs: List of jobs with scores
            
        Returns:
            Dictionary with score statistics
        """
        if not scored_jobs:
            return {
                "avg_score": 0,
                "max_score": 0,
                "min_score": 0,
                "high_quality_count": 0
            }
        
        scores = [j.get("score", 0) for j in scored_jobs]
        avg_score = sum(scores) / len(scores)
        max_score = max(scores)
        min_score = min(scores)
        high_quality_count = len([s for s in scores if s >= 70])
        
        analysis = {
            "avg_score": round(avg_score, 1),
            "max_score": max_score,
            "min_score": min_score,
            "high_quality_count": high_quality_count,
            "total_count": len(scored_jobs)
        }
        
        self.logger.info(
            f"Score distribution: avg={avg_score:.1f}, "
            f"max={max_score}, min={min_score}, "
            f"high_quality={high_quality_count}/{len(scored_jobs)}"
        )
        
        return analysis

