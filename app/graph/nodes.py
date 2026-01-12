"""
LangGraph nodes for JobFlow workflow (Phase 6: Agentic Edition).
Each node is a function that takes state and returns updated state.
Nodes now use internal agents for LLM-driven decision-making.
"""
import logging
import asyncio
from typing import Dict

from app.graph.state import JobFlowState
from app.services.listings import fetch_listings, get_url_by_track
from app.services.scrape import scrape_jobs
from app.services.score import keyword_shortlist, build_prefs, _score_with_llm

# Import internal agents
from app.agents import FetcherAgent, QualityAgent, ScorerAgent, AdvisorAgent

logger = logging.getLogger(__name__)

# Maximum iterations to prevent infinite loops
MAX_FETCH_ATTEMPTS = 2
MAX_SHORTLIST_ATTEMPTS = 2

# Initialize agents (shared across workflow runs)
fetcher_agent = FetcherAgent()
quality_agent = QualityAgent()
scorer_agent = ScorerAgent()
advisor_agent = AdvisorAgent()


# ============================================================================
# Core Workflow Nodes
# ============================================================================

def fetch_listings_node(state: JobFlowState) -> JobFlowState:
    """
    Node 1: Fetch job listings from GitHub.
    
    Args:
        state: Current workflow state
        
    Returns:
        Updated state with raw_listings populated
    """
    logger.info(f"[FETCH NODE] Starting fetch for track={state['track']}, role={state['target_role']}")
    
    state["status"] = "fetching"
    state["iteration_counts"]["fetch_attempts"] += 1
    
    try:
        # Get URL based on track
        url = get_url_by_track(state["track"])
        
        # Fetch listings (30 jobs initially, 50 if expanding)
        fetch_count = 30 if state["iteration_counts"]["fetch_attempts"] == 1 else 50
        raw_listings = fetch_listings(url, last_n=fetch_count)
        
        state["raw_listings"] = raw_listings
        state["fetched_count"] = len(raw_listings)
        
        logger.info(f"[FETCH NODE] Fetched {len(raw_listings)} listings")
        
        # Log decision for transparency
        state["decision_log"].append({
            "node": "fetch_listings",
            "action": "fetch_completed",
            "count": len(raw_listings),
            "attempt": state["iteration_counts"]["fetch_attempts"]
        })
        
    except Exception as e:
        logger.error(f"[FETCH NODE] Error: {e}")
        state["error"] = f"Failed to fetch listings: {str(e)}"
        state["status"] = "error"
    
    return state


def scrape_jobs_node(state: JobFlowState) -> JobFlowState:
    """
    Node 2: Scrape job descriptions from job URLs.
    
    Args:
        state: Current workflow state
        
    Returns:
        Updated state with scraped_jobs populated
    """
    logger.info(f"[SCRAPE NODE] Starting scrape for {len(state['raw_listings'])} jobs")
    
    state["status"] = "scraping"
    
    try:
        # Scrape job descriptions
        scraped_jobs = scrape_jobs(state["raw_listings"])
        
        # Filter to only jobs with valid JD text (≥50 chars)
        valid_jobs = [j for j in scraped_jobs if len(j.get("jd_text", "")) >= 50]
        
        state["scraped_jobs"] = valid_jobs
        state["scraped_count"] = len(valid_jobs)
        
        logger.info(f"[SCRAPE NODE] Scraped {len(valid_jobs)}/{len(state['raw_listings'])} jobs with valid JD")
        
        # Log decision
        state["decision_log"].append({
            "node": "scrape_jobs",
            "action": "scrape_completed",
            "total_scraped": len(scraped_jobs),
            "valid_jobs": len(valid_jobs),
            "success_rate": f"{len(valid_jobs)/len(scraped_jobs)*100:.1f}%" if scraped_jobs else "0%"
        })
        
    except Exception as e:
        logger.error(f"[SCRAPE NODE] Error: {e}")
        state["error"] = f"Failed to scrape jobs: {str(e)}"
        state["status"] = "error"
    
    return state


def shortlist_jobs_node(state: JobFlowState) -> JobFlowState:
    """
    Node 3: Filter jobs using keyword matching.
    
    Args:
        state: Current workflow state
        
    Returns:
        Updated state with shortlisted_jobs populated
    """
    logger.info(f"[SHORTLIST NODE] Starting shortlist for {len(state['scraped_jobs'])} scraped jobs")
    
    state["status"] = "shortlisting"
    state["iteration_counts"]["shortlist_attempts"] += 1
    
    try:
        # Build preferences dict
        prefs = build_prefs(
            state["target_role"],
            state["work_mode"],
            ",".join(state["locations"])
        )
        
        # Apply keyword shortlist
        # On second attempt, relax criteria by allowing generic SWE roles
        strict_mode = state["iteration_counts"]["shortlist_attempts"] == 1
        shortlisted, filtered = keyword_shortlist(
            state["scraped_jobs"],
            state["target_role"],
            state["track"]
        )
        
        state["shortlisted_jobs"] = shortlisted
        state["shortlisted_count"] = len(shortlisted)
        
        logger.info(f"[SHORTLIST NODE] Shortlisted {len(shortlisted)} jobs (attempt {state['iteration_counts']['shortlist_attempts']})")
        
        # Log decision
        state["decision_log"].append({
            "node": "shortlist_jobs",
            "action": "shortlist_completed",
            "count": len(shortlisted),
            "attempt": state["iteration_counts"]["shortlist_attempts"],
            "mode": "strict" if strict_mode else "relaxed"
        })
        
    except Exception as e:
        logger.error(f"[SHORTLIST NODE] Error: {e}")
        state["error"] = f"Failed to shortlist jobs: {str(e)}"
        state["status"] = "error"
    
    return state


def score_jobs_node(state: JobFlowState) -> JobFlowState:
    """
    Node 4: Score jobs using LLM.
    
    Args:
        state: Current workflow state
        
    Returns:
        Updated state with ranked_jobs populated
    """
    logger.info(f"[SCORE NODE] Starting LLM scoring for {len(state['shortlisted_jobs'])} shortlisted jobs")
    
    state["status"] = "scoring"
    
    try:
        # Build preferences dict
        prefs = build_prefs(
            state["target_role"],
            state["work_mode"],
            ",".join(state["locations"])
        )
        
        # Score jobs with LLM
        scored_jobs = _score_with_llm(
            state["shortlisted_jobs"],
            prefs,
            state["resume_text"],
            state["track"]
        )
        
        # Sort by score descending
        scored_jobs.sort(key=lambda x: x.get("score", 0), reverse=True)
        
        state["ranked_jobs"] = scored_jobs
        state["scored_count"] = len(scored_jobs)
        
        logger.info(f"[SCORE NODE] Scored {len(scored_jobs)} jobs")
        
        # Log decision with score distribution
        if scored_jobs:
            avg_score = sum(j.get("score", 0) for j in scored_jobs) / len(scored_jobs)
            max_score = max(j.get("score", 0) for j in scored_jobs)
            min_score = min(j.get("score", 0) for j in scored_jobs)
            
            state["decision_log"].append({
                "node": "score_jobs",
                "action": "scoring_completed",
                "count": len(scored_jobs),
                "avg_score": round(avg_score, 1),
                "max_score": max_score,
                "min_score": min_score
            })
        
    except Exception as e:
        logger.error(f"[SCORE NODE] Error: {e}")
        state["error"] = f"Failed to score jobs: {str(e)}"
        state["status"] = "error"
    
    return state


async def assemble_results_node(state: JobFlowState) -> JobFlowState:
    """
    Node 5: Assemble final results for output (Phase 6: with Advisor Agent insights).
    
    Takes top N ranked jobs and adds career insights from Advisor Agent.
    
    Args:
        state: Current workflow state
        
    Returns:
        Updated state with status="done" and career insights
    """
    logger.info(f"[ASSEMBLE NODE] Assembling top {state['top_n']} results with Advisor insights")
    
    try:
        # Take top N results
        top_results = state["ranked_jobs"][:state["top_n"]]
        
        # Generate career insights using Advisor Agent
        try:
            context = {
                "resume_text": state.get("resume_text", ""),
                "top_jobs": top_results,
                "target_role": state["target_role"]
            }
            
            insights = await advisor_agent.decide(context)
            
            logger.info(
                f"[AGENTIC INSIGHTS] Advisor Agent generated career advice "
                f"(confidence: {insights.get('confidence', 0):.2f})"
            )
            
            # Store insights in state (will be returned in API response)
            state["career_insights"] = {
                "skill_gaps": insights.get("skill_gaps", []),
                "resume_tips": insights.get("resume_tips", []),
                "application_strategy": insights.get("application_strategy", ""),
                "learning_recommendations": insights.get("learning_recommendations", [])
            }
            
            # Log advisor decision
            state["decision_log"].append({
                "node": "assemble_results",
                "agent": "advisor",
                "action": "career_insights_generated",
                "confidence": insights.get("confidence", 0.0),
                "reasoning": insights.get("reasoning", "")
            })
            
        except Exception as e:
            logger.warning(f"[ASSEMBLE NODE] Advisor Agent failed: {e}, continuing without insights")
            state["career_insights"] = {
                "skill_gaps": [],
                "resume_tips": ["Consider tailoring your resume for specific roles"],
                "application_strategy": "Apply to roles that match your experience level",
                "learning_recommendations": []
            }
        
        # Results are already formatted by scoring node
        state["ranked_jobs"] = top_results
        state["status"] = "done"
        
        logger.info(f"[ASSEMBLE NODE] Assembled {len(top_results)} final results with insights")
        
        # Log final decision
        state["decision_log"].append({
            "node": "assemble_results",
            "action": "assembly_completed",
            "final_count": len(top_results),
            "total_decisions": len(state["decision_log"])
        })
        
    except Exception as e:
        logger.error(f"[ASSEMBLE NODE] Error: {e}")
        state["error"] = f"Failed to assemble results: {str(e)}"
        state["status"] = "error"
    
    return state


# ============================================================================
# Decision Functions (Agentic Logic)
# ============================================================================

async def check_scrape_quality(state: JobFlowState) -> str:
    """
    Decision node: Check if we have enough scraped jobs.
    
    AGENTIC DECISION (Phase 6): Uses FetcherAgent LLM to decide whether to expand search.
    
    Args:
        state: Current workflow state
        
    Returns:
        "expand_search" to fetch more jobs, or "continue" to proceed to shortlist
    """
    scraped_count = len(state["scraped_jobs"])
    fetch_attempts = state["iteration_counts"]["fetch_attempts"]
    
    # Prepare context for agent
    context = {
        "scraped_count": scraped_count,
        "target_count": 10,
        "fetch_attempts": fetch_attempts,
        "track": state["track"],
        "target_role": state["target_role"]
    }
    
    # Use Fetcher Agent to make LLM-driven decision
    try:
        decision = await fetcher_agent.decide(context)
        
        # Extract decision and log it
        agent_decision = decision.get("decision", "continue")
        reasoning = decision.get("reasoning", "No reasoning provided")
        confidence = decision.get("confidence", 0.0)
        
        logger.info(
            f"[AGENTIC DECISION] Fetcher Agent: {agent_decision} "
            f"(confidence: {confidence:.2f}) - {reasoning}"
        )
        
        # Log to state for transparency
        state["decision_log"].append({
            "node": "check_scrape_quality",
            "agent": "fetcher",
            "decision": agent_decision,
            "reasoning": reasoning,
            "confidence": confidence,
            "scraped_count": scraped_count,
            "fetch_attempts": fetch_attempts
        })
        
        return agent_decision
        
    except Exception as e:
        logger.error(f"[AGENTIC DECISION] Fetcher Agent failed: {e}, using fallback")
        
        # Fallback to simple heuristic if agent fails
        if scraped_count < 10 and fetch_attempts < MAX_FETCH_ATTEMPTS:
            state["decision_log"].append({
                "node": "check_scrape_quality",
                "decision": "expand_search",
                "reason": f"Fallback heuristic: {scraped_count} jobs scraped (need ≥10)"
            })
            return "expand_search"
        else:
            state["decision_log"].append({
                "node": "check_scrape_quality",
                "decision": "continue",
                "reason": f"Fallback heuristic: sufficient jobs or max attempts reached"
            })
            return "continue"


async def check_shortlist_quality(state: JobFlowState) -> str:
    """
    Decision node: Check if we have enough shortlisted jobs.
    
    AGENTIC DECISION (Phase 6): Uses QualityAgent LLM to decide whether to relax criteria.
    
    Args:
        state: Current workflow state
        
    Returns:
        "relax_criteria" to re-shortlist with relaxed rules, or "score" to proceed to scoring
    """
    shortlisted_count = len(state["shortlisted_jobs"])
    shortlist_attempts = state["iteration_counts"]["shortlist_attempts"]
    
    # Prepare context for agent
    context = {
        "evaluation_type": "shortlist",
        "shortlisted_count": shortlisted_count,
        "target_count": 5,
        "shortlist_attempts": shortlist_attempts,
        "target_role": state["target_role"],
        "track": state["track"]
    }
    
    # Use Quality Agent to make LLM-driven decision
    try:
        decision = await quality_agent.decide(context)
        
        # Extract decision and log it
        agent_decision = decision.get("decision", "score")
        reasoning = decision.get("reasoning", "No reasoning provided")
        confidence = decision.get("confidence", 0.0)
        
        logger.info(
            f"[AGENTIC DECISION] Quality Agent: {agent_decision} "
            f"(confidence: {confidence:.2f}) - {reasoning}"
        )
        
        # Log to state for transparency
        state["decision_log"].append({
            "node": "check_shortlist_quality",
            "agent": "quality",
            "decision": agent_decision,
            "reasoning": reasoning,
            "confidence": confidence,
            "shortlisted_count": shortlisted_count,
            "shortlist_attempts": shortlist_attempts
        })
        
        return agent_decision
        
    except Exception as e:
        logger.error(f"[AGENTIC DECISION] Quality Agent failed: {e}, using fallback")
        
        # Fallback to simple heuristic if agent fails
        if shortlisted_count < 5 and shortlist_attempts < MAX_SHORTLIST_ATTEMPTS:
            state["decision_log"].append({
                "node": "check_shortlist_quality",
                "decision": "relax_criteria",
                "reason": f"Fallback heuristic: {shortlisted_count} jobs shortlisted (need ≥5)"
            })
            return "relax_criteria"
        else:
            state["decision_log"].append({
                "node": "check_shortlist_quality",
                "decision": "score",
                "reason": f"Fallback heuristic: sufficient jobs or max attempts reached"
            })
            return "score"

