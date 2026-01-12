"""
LLM integration for job scoring using Gemini.
"""
import os
import json
import logging
from typing import Dict, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv

try:
    import google.generativeai as genai  # type: ignore
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

load_dotenv()
logger = logging.getLogger(__name__)


class ScoringResult(BaseModel):
    """Structured LLM scoring result."""
    required_qualifications: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    seniority_level: str = "unknown"
    location_fit: str = "unknown"
    red_flags: list[str] = Field(default_factory=list)
    notes: str = ""
    reasons: list[str] = Field(default_factory=list)
    tips: list[str] = Field(default_factory=list)
    ats_keywords: list[str] = Field(default_factory=list)


def configure_gemini() -> bool:
    """
    Configure Gemini API with key from environment.
    
    Returns:
        True if configuration successful, False otherwise
    """
    if not GENAI_AVAILABLE:
        logger.error("google-generativeai package not installed")
        return False
    
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        logger.error("GEMINI_API_KEY not found in environment")
        return False
    
    try:
        genai.configure(api_key=api_key)  # type: ignore
        return True
    except Exception as e:
        logger.error(f"Failed to configure Gemini: {e}")
        return False


def score_job_with_llm(
    jd_text: str,
    resume_text: str,
    target_role: str,
    track: str,
    work_mode: str,
    locations: list
) -> Optional[ScoringResult]:
    """
    Score a job using Gemini LLM.
    
    Args:
        jd_text: Job description text
        resume_text: Candidate resume
        target_role: Target role
        track: "intern" or "new_grad"
        work_mode: Work mode preference
        locations: Preferred locations
        
    Returns:
        ScoringResult object or None if failed
    """
    if not configure_gemini():
        return None
    
    from app.prompts.scoring import SYSTEM_PROMPT, build_user_prompt
    
    try:
        # Create model with JSON response mode
        model = genai.GenerativeModel(  # type: ignore
            'gemini-2.5-flash',
            generation_config={
                "response_mime_type": "application/json",
                "temperature": 0.1,  # Low temperature for consistent output
            }
        )
        
        # Build prompt
        user_prompt = build_user_prompt(
            jd_text, resume_text, target_role, track, work_mode, locations
        )
        
        full_prompt = f"{SYSTEM_PROMPT}\n\n{user_prompt}"
        
        # Generate response
        logger.debug("Calling Gemini API for job scoring...")
        response = model.generate_content(full_prompt)
        
        # Parse JSON response
        result_json = json.loads(response.text)
        
        # Validate and return
        scoring_result = ScoringResult(**result_json)
        logger.debug(f"LLM scoring successful: {scoring_result.seniority_level}, {len(scoring_result.reasons)} reasons")
        
        return scoring_result
        
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse LLM JSON response: {e}")
        logger.debug(f"Response text: {response.text if 'response' in locals() else 'N/A'}")
        return None
    except Exception as e:
        logger.error(f"LLM scoring failed: {e}")
        return None


async def generate_json(prompt: str, temperature: float = 0.1) -> Optional[Dict]:
    """
    Generate JSON response from LLM using Gemini.
    
    This is a generic helper for agents to make LLM-driven decisions.
    
    Args:
        prompt: The prompt to send to the LLM
        temperature: Sampling temperature (0.0-1.0), lower = more deterministic
        
    Returns:
        Parsed JSON dict or None if failed
    """
    if not configure_gemini():
        return None
    
    try:
        # Create model with JSON response mode
        model = genai.GenerativeModel(  # type: ignore
            'gemini-2.5-flash',
            generation_config={
                "response_mime_type": "application/json",
                "temperature": temperature,
            }
        )
        
        # Generate response
        response = model.generate_content(prompt)
        
        # Parse JSON
        result = json.loads(response.text)
        
        return result
        
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse LLM JSON response: {e}")
        logger.debug(f"Response text: {response.text if 'response' in locals() else 'N/A'}")
        return None
    except Exception as e:
        logger.error(f"LLM generate_json failed: {e}")
        return None


def calculate_final_score(
    scoring_result: ScoringResult,
    resume_text: str,
    prefs: Dict
) -> int:
    """
    Calculate final score from LLM-extracted data using deterministic weights.
    
    TECHNICAL-FIRST: Heavily weights technical skill match (70 pts).
    Location/graduation/non-technical factors are minimal or informational only.
    
    Args:
        scoring_result: Structured LLM output
        resume_text: Candidate resume (for matching)
        prefs: User preferences dict
        
    Returns:
        Final score (0-100)
    """
    resume_lower = (resume_text or "").lower()
    score = 0
    
    # 1. Required qualifications match (max 50 points) - TECHNICAL ONLY
    # Ignore non-technical requirements (degree, graduation, academic standing, etc.)
    if scoring_result.required_qualifications:
        matched_count = 0
        total_technical = 0
        
        technical_keywords = ["python", "java", "javascript", "typescript", "react", "spring", 
                            "node", "sql", "html", "css", "git", "api", "framework", "library",
                            "database", "cloud", "aws", "docker", "kubernetes", "c++", "ruby",
                            "go", "rust", "swift", "kotlin", "angular", "vue", "django", "flask",
                            "express", "fastapi", "mongodb", "postgresql", "redis", "graphql",
                            "rest", "testing", "ci/cd", "linux", "bash", "terraform", "jenkins"]
        
        for qual in scoring_result.required_qualifications:
            qual_lower = qual.lower()
            
            # Only count technical requirements for scoring
            is_technical = any(tech in qual_lower for tech in technical_keywords)
            if not is_technical:
                continue  # Skip non-technical requirements
            
            total_technical += 1
            
            # Lenient matching: just need ANY keyword match
            keywords = [kw.strip() for kw in qual_lower.split() if len(kw.strip()) > 2]
            if any(kw in resume_lower for kw in keywords):
                matched_count += 1
        
        # Calculate score based on technical requirements only
        if total_technical > 0:
            required_match_pct = matched_count / total_technical
            score += int(required_match_pct * 50)
        else:
            # No technical requirements listed = assume general software role
            score += 30
    else:
        # No requirements at all = give generous base score
        score += 30
    
    # 2. Preferred skills match (max 25 points) - TECHNICAL FOCUS
    if scoring_result.preferred_skills:
        matched_count = 0
        for skill in scoring_result.preferred_skills:
            # Lenient: any keyword match counts
            keywords = [kw.strip() for kw in skill.lower().split() if len(kw.strip()) > 2]
            if any(kw in resume_lower for kw in keywords):
                matched_count += 1
        
        total = len(scoring_result.preferred_skills)
        preferred_match_pct = matched_count / total if total > 0 else 0
        # 60% match → 15pts, 100% match → 25pts
        score += int(preferred_match_pct * 25)
    else:
        # No preferred skills = neutral, give some points
        score += 10
    
    # 3. Seniority level match (max 15 points)
    level = scoring_result.seniority_level.lower()
    if level in ["intern", "new-grad", "entry", "entry-level"]:
        score += 15
    elif level == "mid":
        score += 10
    elif level in ["senior", "staff", "principal"]:
        score -= 5  # Small penalty for senior roles
    
    # 4. Location fit (max 5 points, -10 penalty for mismatch)
    location_lower = scoring_result.location_fit.lower()
    wanted_locs = [loc.lower() for loc in prefs.get("locations", [])]
    
    if wanted_locs:
        if any(loc in location_lower for loc in wanted_locs):
            score += 5  # Perfect match
        elif "remote" in location_lower:
            score += 5  # Remote is always good
        else:
            score -= 10  # Penalty for wrong location
    else:
        score += 5  # No preference = neutral
    
    # 5. Work mode fit (max 5 points, -5 penalty for mismatch)
    pref_work_mode = prefs.get("work_mode", "none")
    if pref_work_mode != "none":
        if pref_work_mode == "remote" and "remote" in location_lower:
            score += 5
        elif pref_work_mode == "hybrid" and "hybrid" in location_lower:
            score += 5
        elif pref_work_mode == "on-site" and ("onsite" in location_lower or "on-site" in location_lower):
            score += 5
        else:
            score -= 5  # Penalty for work mode mismatch
    
    # 6. Red flags (penalties: -5 per flag) - reduced impact
    # Only technical red flags should heavily impact (e.g., "requires 10 years experience")
    penalties = len(scoring_result.red_flags) * 5
    score -= penalties
    
    # Clamp to 0-100
    return max(0, min(100, score))


