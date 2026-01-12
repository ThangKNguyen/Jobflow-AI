"""
QualityAgent: Evaluates data quality and makes filtering decisions.
"""
import logging
from typing import Dict, Any, List
from app.agents.base import BaseDecisionAgent
from app.integrations.llm import generate_json

logger = logging.getLogger(__name__)


class QualityAgent(BaseDecisionAgent):
    """
    Agent responsible for evaluating dataset quality and deciding next actions.
    
    Agentic Behaviors:
    - Assesses quality of scraped job descriptions
    - Decides if dataset is sufficient for scoring
    - Suggests improvements (fetch more? re-scrape?)
    - Evaluates shortlist quality and decides whether to relax criteria
    """
    
    def __init__(self):
        super().__init__("quality")
    
    async def evaluate_dataset(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate overall dataset quality after scraping.
        
        Context includes:
            - scraped_jobs: list
            - avg_text_length: float
            - target_role: str
            - track: str
            
        Returns decision with:
            - quality_score: int (0-100)
            - decision: "continue" or "needs_improvement"
            - reasoning: str
            - warnings: list[str]
        """
        scraped_count = len(context.get("scraped_jobs", []))
        avg_length = context.get("avg_text_length", 0)
        target_role = context.get("target_role", "Software Engineer")
        
        prompt = f"""You are a Quality Agent evaluating a dataset of scraped job descriptions.

Dataset Metrics:
- Total Jobs Scraped: {scraped_count}
- Average JD Text Length: {avg_length:.0f} characters
- Target Role: {target_role}

Your Task:
Evaluate if this dataset is sufficient for accurate LLM job scoring.

Guidelines:
- Need at least 10 jobs for good results
- Average text length should be > 300 chars (good descriptions)
- Quality score: 0-100 based on completeness and relevance

Return JSON:
{{
  "quality_score": 0-100,
  "decision": "continue" or "needs_improvement",
  "reasoning": "brief explanation",
  "confidence": 0.0-1.0,
  "warnings": ["list of issues, if any"]
}}
"""
        
        try:
            decision = await generate_json(prompt)
            
            if not decision or "quality_score" not in decision:
                self.logger.warning("LLM quality evaluation failed, using heuristic")
                decision = self._heuristic_quality_eval(context)
            
            self.log_decision(decision, context)
            return decision
            
        except Exception as e:
            self.logger.error(f"Quality evaluation failed: {e}")
            return self._heuristic_quality_eval(context)
    
    async def evaluate_shortlist(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate shortlist quality and decide whether to relax criteria.
        
        Context includes:
            - shortlisted_count: int
            - target_count: int (usually 5)
            - shortlist_attempts: int
            - target_role: str
            - track: str
            
        Returns decision with:
            - decision: "relax_criteria" or "score"
            - reasoning: str
            - confidence: float (0-1)
        """
        shortlisted_count = context.get("shortlisted_count", 0)
        target_count = context.get("target_count", 5)
        attempts = context.get("shortlist_attempts", 0)
        target_role = context.get("target_role", "Software Engineer")
        
        prompt = f"""You are a Quality Agent deciding whether to relax job matching criteria.

Current Situation:
- Shortlisted Jobs: {shortlisted_count}
- Target Count: {target_count}
- Shortlist Attempts: {attempts}
- Max Allowed Attempts: 2
- Target Role: {target_role}

Your Task:
Decide whether to relax matching criteria and try again, or proceed to scoring.

Decision Options:
1. "relax_criteria" - Re-run shortlist with broader keyword matching
2. "score" - Proceed to LLM scoring with what we have

Guidelines:
- If shortlisted_count < 5 and attempts < 2: consider relax_criteria
- If attempts >= 2: must score (max attempts reached)
- Consider trade-off: more jobs vs. relevance

Return JSON:
{{
  "decision": "relax_criteria" or "score",
  "reasoning": "why you made this decision (1 sentence)",
  "confidence": 0.0 to 1.0
}}
"""
        
        try:
            decision = await generate_json(prompt)
            
            if not decision or "decision" not in decision:
                self.logger.warning("LLM shortlist decision failed, using heuristic")
                decision = self._heuristic_shortlist_decision(context)
            
            self.log_decision(decision, context)
            return decision
            
        except Exception as e:
            self.logger.error(f"Shortlist evaluation failed: {e}")
            return self._heuristic_shortlist_decision(context)
    
    async def decide(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        General decision method (delegates to specific evaluation methods).
        
        Uses 'evaluation_type' in context to determine which method to call.
        """
        eval_type = context.get("evaluation_type", "dataset")
        
        if eval_type == "shortlist":
            return await self.evaluate_shortlist(context)
        else:
            return await self.evaluate_dataset(context)
    
    def _heuristic_quality_eval(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Fallback heuristic for dataset quality evaluation."""
        scraped_count = len(context.get("scraped_jobs", []))
        avg_length = context.get("avg_text_length", 0)
        
        # Simple scoring
        score = 0
        warnings = []
        
        if scraped_count >= 15:
            score += 50
        elif scraped_count >= 10:
            score += 35
        elif scraped_count >= 5:
            score += 20
        else:
            warnings.append(f"Only {scraped_count} jobs scraped (need ≥10)")
        
        if avg_length >= 400:
            score += 50
        elif avg_length >= 300:
            score += 35
        elif avg_length >= 200:
            score += 20
        else:
            warnings.append(f"Avg text length {avg_length:.0f} chars (prefer ≥300)")
        
        decision = "continue" if score >= 50 else "needs_improvement"
        
        return {
            "quality_score": score,
            "decision": decision,
            "reasoning": f"Heuristic: {scraped_count} jobs, avg {avg_length:.0f} chars",
            "confidence": 0.7,
            "warnings": warnings
        }
    
    def _heuristic_shortlist_decision(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Fallback heuristic for shortlist quality decision."""
        shortlisted_count = context.get("shortlisted_count", 0)
        attempts = context.get("shortlist_attempts", 0)
        
        if shortlisted_count < 5 and attempts < 2:
            return {
                "decision": "relax_criteria",
                "reasoning": f"Heuristic: Only {shortlisted_count} jobs, trying relaxed criteria",
                "confidence": 0.75
            }
        else:
            return {
                "decision": "score",
                "reasoning": f"Heuristic: {shortlisted_count} jobs or max attempts reached",
                "confidence": 0.8
            }

