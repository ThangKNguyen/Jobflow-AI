"""
AdvisorAgent: Provides strategic career advice and resume optimization tips.
"""
import logging
from typing import Dict, Any, List
from app.agents.base import BaseDecisionAgent
from app.integrations.llm import generate_json

logger = logging.getLogger(__name__)


class AdvisorAgent(BaseDecisionAgent):
    """
    Agent responsible for generating career insights and application strategy.
    
    Agentic Behaviors:
    - Analyzes resume vs. job market demand
    - Identifies skill gaps
    - Suggests resume improvements
    - Provides application strategy advice
    """
    
    def __init__(self):
        super().__init__("advisor")
    
    async def decide(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate career insights and advice.
        
        Context includes:
            - resume_text: str
            - top_jobs: list[dict]
            - common_ats_keywords: list[str]
            - target_role: str
            
        Returns decision with:
            - skill_gaps: list[str]
            - resume_tips: list[str]
            - application_strategy: str
            - confidence: float (0-1)
        """
        return await self.generate_insights(context)
    
    async def generate_insights(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate comprehensive career insights.
        
        Args:
            context: Dictionary with resume, jobs, and ATS keywords
            
        Returns:
            Dictionary with career advice
        """
        resume_text = context.get("resume_text", "")
        top_jobs = context.get("top_jobs", [])
        target_role = context.get("target_role", "Software Engineer")
        
        # Extract common keywords from top jobs
        common_keywords = self._extract_common_keywords(top_jobs)
        
        # Check for empty/missing resume FIRST
        if not resume_text or len(resume_text) < 50:
            # No resume provided - give general advice
            return {
                "skill_gaps": common_keywords[:5],  # Use common keywords as suggestions
                "resume_tips": [
                    f"Add {target_role}-relevant projects to your resume",
                    f"Highlight experience with: {', '.join(common_keywords[:3])}"
                ],
                "application_strategy": f"Focus on entry-level {target_role} roles that match your experience",
                "confidence": 0.6,
                "reasoning": "General advice (no resume provided)"
            }
        
        # Identify what's in resume (safe since we checked above)
        resume_lower = resume_text.lower()
        resume_keywords = [kw for kw in common_keywords if kw.lower() in resume_lower]
        missing_keywords = [kw for kw in common_keywords if kw.lower() not in resume_lower]
        
        # Build LLM prompt for personalized advice
        prompt = f"""You are a Career Advisor Agent helping a job seeker improve their application strategy.

Resume Summary:
{resume_text[:800]}...

Target Role: {target_role}

Top Job Keywords (from {len(top_jobs)} best-matching jobs):
{', '.join(common_keywords[:15])}

Keywords in Resume: {', '.join(resume_keywords)}
Keywords Missing: {', '.join(missing_keywords)}

Your Task:
Provide actionable career advice to help this candidate improve their job search success.

Return JSON:
{{
  "skill_gaps": ["list of 3-5 missing skills/keywords that appear frequently in top jobs"],
  "resume_tips": ["list of 2-3 specific resume improvements"],
  "application_strategy": "1-2 sentence strategy for which jobs to prioritize",
  "learning_recommendations": ["list of 1-2 resources/courses to improve skills"],
  "confidence": 0.0-1.0,
  "reasoning": "brief explanation of advice"
}}
"""
        
        try:
            insights = await generate_json(prompt)
            
            if not insights or "skill_gaps" not in insights:
                self.logger.warning("LLM insights failed, using heuristic")
                insights = self._heuristic_insights(context, common_keywords, missing_keywords)
            
            self.log_decision(insights, context)
            return insights
            
        except Exception as e:
            self.logger.error(f"Advisor insights failed: {e}")
            return self._heuristic_insights(context, common_keywords, missing_keywords)
    
    def _extract_common_keywords(self, top_jobs: List[Dict[str, Any]]) -> List[str]:
        """
        Extract common ATS keywords from top jobs.
        
        Args:
            top_jobs: List of top-ranked jobs
            
        Returns:
            List of common keywords (sorted by frequency)
        """
        keyword_freq: Dict[str, int] = {}
        
        for job in top_jobs[:5]:  # Look at top 5 jobs
            ats_keywords = job.get("ats_keywords", [])
            for kw in ats_keywords:
                keyword_freq[kw] = keyword_freq.get(kw, 0) + 1
        
        # Sort by frequency, descending
        sorted_keywords = sorted(
            keyword_freq.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Return top 20 keywords
        return [kw for kw, _ in sorted_keywords[:20]]
    
    def _heuristic_insights(
        self,
        context: Dict[str, Any],
        common_keywords: List[str],
        missing_keywords: List[str]
    ) -> Dict[str, Any]:
        """Fallback heuristic insights if LLM fails."""
        target_role = context.get("target_role", "Software Engineer")
        
        return {
            "skill_gaps": missing_keywords[:5] if missing_keywords else ["No major gaps identified"],
            "resume_tips": [
                f"Highlight {target_role}-relevant projects more prominently",
                f"Add specific technologies: {', '.join(common_keywords[:3])}"
            ],
            "application_strategy": f"Prioritize roles that match your core skills and experience level",
            "learning_recommendations": [
                f"Consider courses on: {', '.join(missing_keywords[:2])}" if missing_keywords else "Continue building projects"
            ],
            "confidence": 0.65,
            "reasoning": "Heuristic fallback: basic keyword analysis"
        }

