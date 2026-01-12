"""
Service for scoring and ranking jobs based on preferences.
"""
import os
import re
import logging
from typing import List, Dict, Tuple

logger = logging.getLogger(__name__)


def clamp(val: int, lo: int = 0, hi: int = 100) -> int:
    """Clamp value between lo and hi."""
    return max(lo, min(hi, val))


def build_prefs(target_role: str, work_mode: str, preferred_locations_raw: str) -> Dict:
    """
    Normalize user preferences.
    
    Args:
        target_role: Desired job role (e.g., "ML Engineer")
        work_mode: Work mode preference (remote/hybrid/on-site/none)
        preferred_locations_raw: Comma-separated location list
        
    Returns:
        Normalized preferences dict
    """
    locs = [l.strip() for l in preferred_locations_raw.split(",") if l.strip()]
    wm = (work_mode or "").strip().lower()
    
    if wm in {"none", "no", "n/a", "any", "no preference", "no pref"}:
        wm = "none"
    elif wm not in {"remote", "hybrid", "on-site"}:
        wm = "none"
    
    return {
        "target_role": (target_role or "").strip().lower(),
        "work_mode": wm,
        "locations": locs,
    }


# Role-specific keywords for heuristic scoring
def _contains_any(text: str, phrases: List[str]) -> bool:
    """Check if text contains any of the phrases."""
    t = text.lower()
    return any(p in t for p in phrases)


# ML/AI Engineer keywords
ML_MUST = [
    "machine learning", " ml ", " ml-", " ml/", "(ml)", "/ml", "ml engineer",
    "ai ", " ai-", " ai/", "(ai)", "/ai", "ai engineer", "artificial intelligence",
    "deep learning", "pytorch", "tensorflow", "inference", "llm", "computer vision",
    "genai", "gen ai", "generative ai",
]
ML_NICE = [
    "cuda", "gpu", "distributed training", "embedding", "langgraph",
    "feature engineering", "data pipeline", "model serving", "mlops",
]

# Frontend Engineer keywords
FRONTEND_MUST = [
    "frontend", "front-end", "front end", "react", "angular", "vue",
    "javascript", " js ", "typescript", "html", "css", "web development",
]
FRONTEND_NICE = [
    "redux", "next.js", "webpack", "tailwind", "sass", "responsive design",
    "dom", "spa", "progressive web app", "pwa", "ui/ux", "figma",
]

# Backend Engineer keywords
BACKEND_MUST = [
    "backend", "back-end", "back end", "api", "rest", "graphql",
    "server", "database", "sql", "nosql", "microservices",
]
BACKEND_NICE = [
    "node.js", "express", "django", "flask", "fastapi", "spring boot",
    "postgresql", "mongodb", "redis", "kafka", "rabbitmq", "orm",
]

# Full-stack Engineer keywords
FULLSTACK_MUST = [
    "fullstack", "full-stack", "full stack", "frontend", "backend",
    "web development", "javascript", "typescript", "react", "node",
]
FULLSTACK_NICE = [
    "next.js", "express", "rest api", "database", "sql", "mongodb",
    "docker", "git", "ci/cd", "deployment", "aws", "cloud",
]

# DevOps/SRE keywords
DEVOPS_MUST = [
    "devops", "sre", "site reliability", "infrastructure", "cloud",
    "kubernetes", "k8s", "docker", "ci/cd", "terraform", "ansible",
]
DEVOPS_NICE = [
    "aws", "azure", "gcp", "jenkins", "gitlab", "github actions",
    "monitoring", "prometheus", "grafana", "helm", "istio", "linux",
]

# Mobile Engineer keywords
MOBILE_MUST = [
    "mobile", "ios", "android", "react native", "flutter",
    "swift", "kotlin", "objective-c", "java", "mobile app",
]
MOBILE_NICE = [
    "xcode", "android studio", "app store", "play store", "firebase",
    "push notifications", "mobile ui", "core data", "room", "realm",
]

# Systems/Hardware Engineer keywords
SYSTEMS_MUST = [
    "systems", "embedded", "firmware", "hardware", "c++", " c ",
    "kernel", "rtos", "low-level", "device driver", "fpga",
]
SYSTEMS_NICE = [
    "verilog", "vhdl", "arm", "risc", "assembly", "microcontroller",
    "oscilloscope", "logic analyzer", "spi", "i2c", "uart", "pcb",
]

# Data Engineer/Scientist keywords
DATA_MUST = [
    "data engineer", "data scientist", "data analyst", "analytics",
    "etl", "pipeline", "warehouse", "spark", "hadoop", "bigquery",
]
DATA_NICE = [
    "airflow", "dbt", "snowflake", "redshift", "databricks", "pandas",
    "numpy", "jupyter", "tableau", "power bi", "sql", "python",
]

# Common exclusions and signals
ANTI_PM = ["product manager", "product management", " pm "]

JUNIOR_SIGS = [
    "new grad", "new-grad",
    "entry level", "entry-level",
    "college graduate", "recent graduate",
    "0-1 years", "0–1 years", "0-2 years", "0–2 years", "intern",
]


def _detect_role_type(target_role: str) -> str:
    """Detect the type of role from target role string."""
    tr = (target_role or "").lower()
    
    # ML/AI
    if any(kw in tr for kw in ["ml", "machine learning", "ai engineer", "artificial intelligence"]):
        return "ml"
    # Frontend
    elif any(kw in tr for kw in ["frontend", "front-end", "front end", "ui", "react", "angular", "vue"]):
        return "frontend"
    # Backend
    elif any(kw in tr for kw in ["backend", "back-end", "back end", "server", "api"]):
        return "backend"
    # Full-stack
    elif any(kw in tr for kw in ["fullstack", "full-stack", "full stack"]):
        return "fullstack"
    # DevOps/SRE
    elif any(kw in tr for kw in ["devops", "sre", "site reliability", "infrastructure", "cloud"]):
        return "devops"
    # Mobile
    elif any(kw in tr for kw in ["mobile", "ios", "android", "react native", "flutter"]):
        return "mobile"
    # Systems/Hardware
    elif any(kw in tr for kw in ["systems", "embedded", "firmware", "hardware"]):
        return "systems"
    # Data
    elif any(kw in tr for kw in ["data engineer", "data scientist", "data analyst"]):
        return "data"
    else:
        return "generic"


def score_job(job: Dict, jd_text: str, resume_text: str, prefs: Dict) -> Dict:
    """
    Enhanced heuristic scorer with detailed reasoning and specific keyword analysis.
    
    Args:
        job: Job object dict
        jd_text: Job description text
        resume_text: Candidate resume text
        prefs: User preferences dict
        
    Returns:
        Dict with score, detailed reasons, and actionable tips
    """
    jd_lower = (jd_text or "").lower()
    title_lower = (job.get("title") or "").lower()
    resume_lower = (resume_text or "").lower()
    reasons, tips = [], []
    score = 50  # neutral base
    score_breakdown = []  # Track what contributed to the score
    
    # Detect role type
    role_type = _detect_role_type(prefs.get("target_role", ""))
    
    # Select appropriate keywords based on role type
    role_keywords_map = {
        "ml": (ML_MUST, ML_NICE, "ML/AI"),
        "frontend": (FRONTEND_MUST, FRONTEND_NICE, "Frontend"),
        "backend": (BACKEND_MUST, BACKEND_NICE, "Backend"),
        "fullstack": (FULLSTACK_MUST, FULLSTACK_NICE, "Full-stack"),
        "devops": (DEVOPS_MUST, DEVOPS_NICE, "DevOps/SRE"),
        "mobile": (MOBILE_MUST, MOBILE_NICE, "Mobile"),
        "systems": (SYSTEMS_MUST, SYSTEMS_NICE, "Systems/Hardware"),
        "data": (DATA_MUST, DATA_NICE, "Data Engineering/Science"),
    }
    
    if role_type in role_keywords_map:
        must_keywords, nice_keywords, role_name = role_keywords_map[role_type]
        
        # Find specific keywords from JD
        jd_keywords_found = [kw for kw in must_keywords + nice_keywords if kw in jd_lower]
        resume_keywords_found = [kw for kw in jd_keywords_found if kw in resume_lower]
        missing_keywords = [kw for kw in jd_keywords_found if kw not in resume_lower]
        
        # Role family alignment - CHECK TITLE FIRST
        title_keywords = [kw for kw in must_keywords if kw in title_lower]
        
        if title_keywords:
            score += 25
            score_breakdown.append("+25 (role match)")
            keywords_str = ", ".join(title_keywords[:3])
            reasons.append(f"✓ Title mentions {role_name} keywords: {keywords_str} (+25 pts)")
            
            # Check which JD keywords you already have
            if resume_keywords_found:
                match_pct = len(resume_keywords_found) / len(jd_keywords_found) * 100 if jd_keywords_found else 0
                matched_str = ", ".join(resume_keywords_found[:4])
                reasons.append(f"✓ Your resume matches {len(resume_keywords_found)}/{len(jd_keywords_found)} key technologies: {matched_str} ({int(match_pct)}% match)")
        else:
            # Check body for role keywords
            jd_preview = jd_lower[:1000]
            body_keywords = [kw for kw in must_keywords if kw in jd_preview]
            
            if len(body_keywords) >= 2:
                score += 15
                score_breakdown.append("+15 (role in JD)")
                reasons.append(f"✓ JD mentions {role_name} keywords: {', '.join(body_keywords[:3])} (+15 pts)")
            else:
                score -= 20
                score_breakdown.append("-20 (role mismatch)")
                reasons.append(f"✗ Limited {role_name} focus detected - may not align with your target role (-20 pts)")
        
        # Check for Product Management (exclusion)
        if _contains_any(title_lower, ANTI_PM) or _contains_any(jd_lower[:500], ANTI_PM):
            score -= 25
            score_breakdown.append("-25 (PM role)")
            reasons.append("✗ Contains Product Management keywords - not a pure engineering role (-25 pts)")
    
    else:
        # Generic fallback for unrecognized roles
        target_role_tokens = [t for t in (prefs.get("target_role", "").split()) if t]
        if any(tok in title_lower for tok in target_role_tokens):
            score += 18
            score_breakdown.append("+18 (title match)")
            reasons.append(f"✓ Title matches target role '{prefs.get('target_role','')}' (+18 pts)")
        elif any(tok in jd_lower for tok in target_role_tokens):
            score += 10
            score_breakdown.append("+10 (JD mention)")
            reasons.append(f"✓ JD mentions your target role (+10 pts)")
    
    # Common scoring factors (apply to all roles)
    
    # Level fit
    level_keywords_found = [sig for sig in JUNIOR_SIGS if sig in jd_lower or sig in title_lower]
    if level_keywords_found:
        score += 12
        score_breakdown.append("+12 (level fit)")
        level_str = level_keywords_found[0]
        reasons.append(f"✓ Appropriate experience level: mentions '{level_str}' (+12 pts)")
    
    # Experience requirements (red flag)
    years_match = re.search(r"\b([5-9])\+?\s+years", jd_lower)
    if years_match:
        score -= 30
        score_breakdown.append("-30 (exp req)")
        years = years_match.group(1)
        reasons.append(f"✗ Requires {years}+ years of experience - may be too senior for interns/new-grads (-30 pts)")
    
    # Work mode
    pref = prefs.get("work_mode", "none")
    if pref != "none":
        remote_hits = any(w in jd_lower for w in ["remote", "work from home", "fully remote"])
        onsite_hits = any(w in jd_lower for w in ["on-site", "onsite", "in-office", "in office"])
        hybrid_hits = "hybrid" in jd_lower
        
        if pref == "remote" and remote_hits:
            score += 8
            score_breakdown.append("+8 (remote)")
            reasons.append(f"✓ Offers remote work - matches your preference (+8 pts)")
        elif pref == "on-site" and onsite_hits:
            score += 8
            score_breakdown.append("+8 (onsite)")
            reasons.append(f"✓ On-site position - matches your preference (+8 pts)")
        elif pref == "hybrid" and hybrid_hits:
            score += 8
            score_breakdown.append("+8 (hybrid)")
            reasons.append(f"✓ Hybrid work model - matches your preference (+8 pts)")
        elif pref == "remote" and onsite_hits and not remote_hits:
            score -= 8
            score_breakdown.append("-8 (mode conflict)")
            reasons.append(f"✗ On-site only, but you prefer remote (-8 pts)")
    
    # Location
    wanted_locs = prefs.get("locations", []) or []
    if wanted_locs:
        job_locs = [l.lower() for l in job.get("locations", [])]
        matched_loc = None
        for wl in wanted_locs:
            wll = wl.lower()
            if any(wll in jl for jl in job_locs):
                matched_loc = wl
                score += 8
                score_breakdown.append("+8 (location)")
                reasons.append(f"✓ Located in {wl} - matches your preference (+8 pts)")
                break
            elif wll in jd_lower:
                matched_loc = wl
                score += 6
                score_breakdown.append("+6 (location)")
                reasons.append(f"✓ JD mentions {wl} (+6 pts)")
                break
    
    # Generate actionable resume tips
    if role_type in role_keywords_map:
        must_keywords, nice_keywords, role_name = role_keywords_map[role_type]
        
        # Find missing keywords from JD that should be on resume
        all_keywords = must_keywords + nice_keywords
        missing_in_resume = [kw for kw in all_keywords if kw in jd_lower and kw not in resume_lower]
        
        if missing_in_resume:
            # Prioritize must-have keywords
            missing_must = [kw for kw in missing_in_resume if kw in must_keywords]
            missing_nice = [kw for kw in missing_in_resume if kw in nice_keywords]
            
            if missing_must:
                tips.append(f"Add core {role_name} skills mentioned in JD: {', '.join(missing_must[:4])}")
            if missing_nice:
                tips.append(f"Consider adding advanced skills if applicable: {', '.join(missing_nice[:3])}")
        
        # Check for specific technologies in JD that aren't in our predefined lists
        tech_patterns = [
            r'\b(python|java|javascript|typescript|go|rust|c\+\+|ruby|php|swift|kotlin)\b',
            r'\b(react|angular|vue|node\.js|express|django|flask|spring|\.net)\b',
            r'\b(aws|azure|gcp|docker|kubernetes|terraform|jenkins|github actions)\b',
            r'\b(mysql|postgresql|mongodb|redis|elasticsearch|cassandra)\b',
        ]
        
        for pattern in tech_patterns:
            jd_tech_matches = set(re.findall(pattern, jd_lower))
            resume_tech_matches = set(re.findall(pattern, resume_lower))
            missing_tech = jd_tech_matches - resume_tech_matches
            
            if missing_tech and len(tips) < 5:  # Limit total tips
                tips.append(f"JD specifically mentions: {', '.join(sorted(missing_tech)[:3])} - add these if you have experience")
    
    # Add score summary
    final_score = clamp(score)
    score_summary = " ".join(score_breakdown[:6])  # Show first 6 components
    if score_breakdown:
        reasons.insert(0, f"Score breakdown: {score_summary}")
    
    return {
        "score": final_score,
        "reasons": reasons,
        "tips": tips if tips else ["Review the JD for specific technologies and add relevant ones to your resume"],
    }


def keyword_shortlist(job_objs: List[Dict], target_role: str, track: str) -> Tuple[List[Dict], List[Dict]]:
    """
    Filter jobs using role-based keyword matching before LLM scoring.
    
    Filters based on:
    - JD availability (must have usable text)
    - Title contains target role keywords
    - NOT a non-engineering role (PM, analyst, etc.)
    
    Note: Level checking removed since GitHub sources are already filtered by track.
    
    Args:
        job_objs: List of job objects
        target_role: Target role (e.g., "ml engineer", "frontend", "backend")
        track: "intern" or "new_grad" (informational only)
        
    Returns:
        Tuple of (shortlisted_jobs, filtered_out_jobs)
    """
    logger.info(f"Shortlisting {len(job_objs)} jobs for target role: '{target_role}'")
    
    target_lower = (target_role or "").lower()
    shortlisted = []
    filtered_out = []
    
    # Detect role type for conflict checking
    role_type = _detect_role_type(target_role)
    
    # Define strict role keywords based on target role
    role_keywords = []
    
    # ML/AI roles
    if any(kw in target_lower for kw in ["ml", "machine learning", "ai", "artificial intelligence"]):
        role_keywords = ["machine learning", "ml engineer", "ml intern", "ai engineer", 
                         "ai/ml", "ml/ai", "ai/software", "software/ai", "ai & ml", "ml & ai",
                         "/ml", "ml/", "/ai", "ai/", " ai ", " ml ", "ai ", "ml ",
                         "genai", "gen ai", "generative ai", "artificial intelligence",
                         "data scientist", "research scientist", "ai research", "ml research"]
    
    # Frontend roles
    elif any(kw in target_lower for kw in ["frontend", "front-end", "front end", "ui", "react", "angular", "vue"]):
        role_keywords = ["frontend", "front-end", "front end", "ui engineer", "react", "angular", "vue", "web developer", "javascript"]
    
    # Backend roles
    elif any(kw in target_lower for kw in ["backend", "back-end", "back end", "server", "api"]):
        role_keywords = ["backend", "back-end", "back end", "server", "api", "java", "python", "node", "golang", "database"]
    
    # Full-stack roles
    elif any(kw in target_lower for kw in ["fullstack", "full-stack", "full stack"]):
        role_keywords = ["fullstack", "full-stack", "full stack", "full stack", "software engineer", "web developer"]
    
    # DevOps/SRE roles
    elif any(kw in target_lower for kw in ["devops", "sre", "site reliability", "infrastructure", "cloud"]):
        role_keywords = ["devops", "sre", "site reliability", "infrastructure", "cloud", "platform", "kubernetes", "aws", "azure"]
    
    # Mobile roles
    elif any(kw in target_lower for kw in ["mobile", "ios", "android", "react native", "flutter"]):
        role_keywords = ["mobile", "ios", "android", "react native", "flutter", "swift", "kotlin"]
    
    # Systems/Embedded roles
    elif any(kw in target_lower for kw in ["systems", "embedded", "firmware", "hardware"]):
        role_keywords = ["systems", "embedded", "firmware", "hardware", "c++", "kernel", "rtos", "fpga"]
    
    # Data roles
    elif any(kw in target_lower for kw in ["data engineer", "data scientist", "data analyst", "data"]):
        role_keywords = ["data engineer", "data scientist", "data analyst", "analytics", "etl", "pipeline", "warehouse"]
    
    # Generic software engineer (broad match)
    elif any(kw in target_lower for kw in ["software", "swe", "engineer", "developer"]):
        role_keywords = ["software engineer", "swe", "software developer", "engineer", "developer", "programming"]
    
    else:
        # Custom role: split target role into tokens
        role_keywords = [token for token in target_lower.split() if len(token) > 2]
        logger.info(f"Using custom keywords: {role_keywords}")
    
    # Exclude keywords (strict)
    exclude_keywords = [
        "product manager", "product management", " pm ",
        "program manager", "project manager",
        "technical program manager", "tpm",
        "recruiter", "coordinator", "assistant",
        "sales", "marketing", "analyst"
    ]
    
    # Define generic SWE titles that should always be considered
    generic_swe_patterns = [
        "software engineer",
        "software developer", 
        "swe",
        "engineer i",
        "engineer ii",
        "engineer iii",
        "associate engineer",
        "junior engineer",
        "entry level engineer"
    ]
    
    # Define conflicting role keywords (explicit other specializations)
    # These are roles that conflict with specific searches
    conflicting_roles = {
        "frontend": ["backend", "back-end", "back end", "devops", "sre", "mobile", "ios", "android", 
                     "data engineer", "data scientist", "machine learning", "ml engineer", "ai engineer", "ai/ml",
                     "embedded", "firmware", "hardware", "systems engineer"],
        "backend": ["frontend", "front-end", "front end", "mobile", "ios", "android",
                    "data scientist", "machine learning", "ml engineer", "ai engineer", "ai/ml",
                    "embedded", "firmware", "hardware", "devops", "sre"],
        "fullstack": ["mobile", "ios", "android", "embedded", "firmware", "hardware",
                      "data scientist", "machine learning", "ml engineer", "ai engineer", "ai/ml"],
        "ml": ["frontend", "front-end", "front end", "backend", "back-end", "back end", 
               "mobile", "ios", "android", "embedded", "firmware", "hardware", "devops", "sre"],
        "mobile": ["backend", "back-end", "back end", "frontend", "front-end", "front end", "devops", "sre",
                   "data engineer", "machine learning", "ml engineer", "ai/ml", "embedded", "firmware"],
        "devops": ["frontend", "front-end", "front end", "backend", "back-end", "back end", "mobile", "ios", "android",
                   "data scientist", "machine learning", "ml engineer", "ai/ml", "embedded"],
        "systems": ["frontend", "front-end", "front end", "backend", "back-end", "back end", "mobile", "ios", "android",
                    "devops", "sre", "data scientist", "machine learning", "ai/ml"],
        "data": ["frontend", "front-end", "front end", "backend", "back-end", "back end", "mobile", "ios", "android",
                 "embedded", "firmware", "hardware", "devops", "sre"],
        "generic": []  # Generic SWE has no conflicts - accepts everything
    }
    
    for job in job_objs:
        title = job.get("title", "").lower()
        jd_text = job.get("jd_text", "")
        
        # FIRST: Check if JD is available (minimum 50 chars = meaningful content)
        if not jd_text or len(jd_text) < 50:
            filtered_out.append(job)
            logger.debug(f"Filtered out (no JD): {job.get('company')} - {job.get('title')}")
            continue
        
        jd_lower = jd_text.lower()
        
        # Check if excluded role (PM, non-engineering)
        is_excluded = any(excl in title or excl in jd_lower[:500] for excl in exclude_keywords)
        if is_excluded:
            filtered_out.append(job)
            logger.debug(f"Filtered out (excluded role): {job.get('company')} - {job.get('title')}")
            continue
        
        # NEW LOGIC: Three-tier matching
        # 1. Check if title explicitly matches target role
        explicit_match = any(keyword in title for keyword in role_keywords)
        
        # 2. Check if title is generic SWE (should be considered for any search)
        is_generic_swe = any(pattern in title for pattern in generic_swe_patterns)
        
        # 3. Check if title has conflicting role keywords
        conflicts = conflicting_roles.get(role_type, [])
        has_conflict = any(conflict in title for conflict in conflicts)
        
        # Decision logic:
        # - Explicit match → Always include
        # - Generic SWE without conflicts → Include
        # - Generic SWE with conflicts → Exclude
        # - No match and not generic → Exclude
        
        if explicit_match:
            shortlisted.append(job)
            logger.debug(f"Shortlisted (explicit match): {job.get('company')} - {job.get('title')}")
        elif is_generic_swe and not has_conflict:
            shortlisted.append(job)
            logger.debug(f"Shortlisted (generic SWE): {job.get('company')} - {job.get('title')}")
        elif is_generic_swe and has_conflict:
            filtered_out.append(job)
            logger.debug(f"Filtered out (generic but conflicting): {job.get('company')} - {job.get('title')}")
        else:
            filtered_out.append(job)
            logger.debug(f"Filtered out (role mismatch): {job.get('company')} - {job.get('title')}")
    
    logger.info(f"Shortlist complete: {len(shortlisted)} jobs passed, {len(filtered_out)} filtered out")
    
    return shortlisted, filtered_out


def rank_jobs_hybrid(
    job_objs: List[Dict],
    prefs: Dict,
    resume_text: str,
    track: str,
    use_llm: bool = True
) -> List[Dict]:
    """
    Hybrid scoring: Keyword shortlist → LLM scoring → Weighted ranking.
    
    Args:
        job_objs: List of job objects with jd_text
        prefs: User preferences
        resume_text: Candidate resume
        track: "intern" or "new_grad"
        use_llm: Whether to use LLM scoring (falls back to heuristic if False)
        
    Returns:
        Sorted list of jobs with scores, reasons, tips
    """
    if not job_objs:
        return []
    
    target_role = prefs.get("target_role", "")
    
    # Step 1: Keyword shortlist
    shortlisted, filtered_out = keyword_shortlist(job_objs, target_role, track)
    
    if not shortlisted:
        logger.warning("No jobs passed shortlist! Falling back to top 10 by heuristic")
        # Fall back to heuristic scoring for all jobs
        return rank_jobs(job_objs, prefs, resume_text)
    
    # Step 2: LLM scoring for shortlisted jobs
    scorer = os.getenv("SCORER", "llm").lower()
    
    if use_llm and scorer == "llm":
        logger.info(f"Using LLM scoring for {len(shortlisted)} shortlisted jobs")
        scored = _score_with_llm(shortlisted, prefs, resume_text, track)
    else:
        logger.info(f"Using heuristic scoring for {len(shortlisted)} shortlisted jobs")
        scored = _score_with_heuristic(shortlisted, prefs, resume_text)
    
    # Note: Filtered out jobs are NOT included in results
    # They either have no JD (job removed) or don't match role criteria
    logger.info(f"Excluded {len(filtered_out)} jobs (no JD or role mismatch)")
    
    # Sort by score
    scored.sort(key=lambda j: j["score"], reverse=True)
    if scored:
        logger.info(f"Ranking complete: Top score = {scored[0]['score']}, Bottom score = {scored[-1]['score']}")
    else:
        logger.warning("No jobs scored - all were filtered out")
    
    return scored


def _score_with_llm(job_objs: List[Dict], prefs: Dict, resume_text: str, track: str) -> List[Dict]:
    """Score jobs using LLM (Gemini)."""
    from app.integrations.llm import score_job_with_llm, calculate_final_score
    
    scored = []
    for idx, job in enumerate(job_objs, 1):
        logger.info(f"[{idx}/{len(job_objs)}] LLM scoring: {job['company']} - {job['title']}")
        
        # Call LLM
        scoring_result = score_job_with_llm(
            jd_text=job["jd_text"],
            resume_text=resume_text,
            target_role=prefs.get("target_role", ""),
            track=track,
            work_mode=prefs.get("work_mode", "none"),
            locations=prefs.get("locations", [])
        )
        
        if scoring_result:
            # Calculate final score using deterministic weights
            final_score = calculate_final_score(scoring_result, resume_text, prefs)
            
            scored.append({
                **job,
                "score": final_score,
                "reasons": scoring_result.reasons,
                "tips": scoring_result.tips,
                "ats_keywords": scoring_result.ats_keywords,
            })
        else:
            # LLM failed, fall back to heuristic for this job
            logger.warning(f"LLM scoring failed for {job['company']}, using heuristic")
            result = score_job(job, job["jd_text"], resume_text, prefs)
            scored.append({
                **job,
                "score": result["score"],
                "reasons": result["reasons"],
                "tips": result["tips"],
            })
    
    return scored


def _score_with_heuristic(job_objs: List[Dict], prefs: Dict, resume_text: str) -> List[Dict]:
    """Score jobs using heuristic (old method)."""
    scored = []
    for job in job_objs:
        result = score_job(job, job["jd_text"], resume_text, prefs)
        scored.append({
            **job,
            "score": result["score"],
            "reasons": result["reasons"],
            "tips": result["tips"],
        })
    return scored


def rank_jobs(job_objs: List[Dict], prefs: Dict, resume_text: str) -> List[Dict]:
    """
    Score and rank jobs by fit (old heuristic method, kept for backwards compatibility).
    
    Args:
        job_objs: List of job objects with jd_text
        prefs: User preferences
        resume_text: Candidate resume
        
    Returns:
        Sorted list of jobs with scores, reasons, tips (excludes jobs without JDs)
    """
    logger.info(f"Scoring {len(job_objs)} jobs (heuristic)")
    
    scored = []
    excluded_count = 0
    
    for job in job_objs:
        jd_text = job.get("jd_text", "")
        
        # Skip jobs without usable JD text
        if not jd_text or len(jd_text) < 50:
            excluded_count += 1
            logger.debug(f"Skipping {job.get('company')} - {job.get('title')} (no JD)")
            continue
        
        result = score_job(job, jd_text, resume_text, prefs)
        scored.append({
            **job,
            "score": result["score"],
            "reasons": result["reasons"],
            "tips": result["tips"],
        })
    
    if excluded_count > 0:
        logger.info(f"Excluded {excluded_count} jobs without JD text")
    
    scored.sort(key=lambda j: j["score"], reverse=True)
    logger.info(f"Ranking complete: {len(scored)} jobs scored")
    
    return scored

