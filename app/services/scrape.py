"""
Service for scraping job descriptions with throttling, retries, and snapshots.
"""
import time
import random
import hashlib
import logging
import json
from pathlib import Path
from typing import List, Dict, Optional
from collections import defaultdict
from datetime import datetime, UTC

import requests
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from urllib.parse import urlparse

from app.utils.scrape_adapters import choose_adapter

logger = logging.getLogger(__name__)

# Throttling state
_last_request: Dict[str, float] = defaultdict(float)
MIN_DELAY = 0.8
MAX_DELAY = 1.2

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36"
    )
}

SNAPSHOTS_DIR = Path("data/snapshots")


def generate_job_id(url: str) -> str:
    """
    Generate a unique, filesystem-safe ID from a URL.
    
    Args:
        url: Job posting URL
        
    Returns:
        12-character hash string
    """
    return hashlib.md5(url.encode()).hexdigest()[:12]


def get_domain(url: str) -> str:
    """Extract domain from URL."""
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return "unknown"


def throttle(domain: str) -> None:
    """
    Rate-limit requests to the same domain.
    
    Args:
        domain: Domain name to throttle
    """
    elapsed = time.time() - _last_request[domain]
    if elapsed < MIN_DELAY:
        delay = random.uniform(MIN_DELAY, MAX_DELAY)
        logger.debug(f"Throttling {domain} for {delay:.2f}s")
        time.sleep(delay)
    _last_request[domain] = time.time()


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type((requests.HTTPError, requests.ConnectionError)),
    reraise=True
)
def fetch_with_retry(url: str) -> requests.Response:
    """
    Fetch URL with exponential backoff retry logic.
    
    Args:
        url: URL to fetch
        
    Returns:
        Response object
        
    Raises:
        requests.RequestException: If all retries fail
    """
    domain = get_domain(url)
    throttle(domain)
    
    logger.debug(f"Fetching {url}")
    resp = requests.get(url, timeout=15, headers=HEADERS)
    
    # Raise for 4xx/5xx status codes
    if resp.status_code >= 400:
        logger.warning(f"HTTP {resp.status_code} for {url}")
        resp.raise_for_status()
    
    return resp


def save_snapshot(job_id: str, url: str, html: str, text: str, error: Optional[str] = None) -> None:
    """
    Save HTML, text, and metadata snapshots for debugging.
    
    Args:
        job_id: Unique job identifier
        url: Original URL
        html: Raw HTML content
        text: Extracted text
        error: Error message if extraction failed
    """
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save HTML
    html_path = SNAPSHOTS_DIR / f"{job_id}.html"
    html_path.write_text(html, encoding="utf-8", errors="ignore")
    
    # Save extracted text
    text_path = SNAPSHOTS_DIR / f"{job_id}.txt"
    text_path.write_text(text or "(empty)", encoding="utf-8", errors="ignore")
    
    # Save metadata
    metadata = {
        "job_id": job_id,
        "url": url,
        "timestamp": datetime.now(UTC).isoformat(),
        "html_size": len(html),
        "text_size": len(text),
        "error": error,
    }
    meta_path = SNAPSHOTS_DIR / f"{job_id}.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    
    logger.debug(f"Saved snapshots for {job_id}")


def fetch_job_description(url: str, min_length: int = 100) -> Dict[str, any]:
    """
    Fetch and extract job description from URL.
    
    Args:
        url: Job posting URL
        min_length: Minimum acceptable text length
        
    Returns:
        Dict with keys: ok (bool), text (str), error (str), job_id (str)
    """
    job_id = generate_job_id(url)
    domain = get_domain(url)
    
    try:
        resp = fetch_with_retry(url)
        html = resp.text
        
        # Choose and apply adapter
        adapter = choose_adapter(url)
        adapter_name = adapter.__class__.__name__
        logger.debug(f"Using {adapter_name} for {domain}")
        
        data = adapter.extract(html)
        text = data.get("text", "") or ""
        
        # Determine if extraction was successful
        error = None
        if not text:
            error = "no_useful_content"
            logger.warning(f"[{job_id}] No content extracted from {url} (adapter: {adapter_name})")
        elif len(text) < min_length:
            error = "short_content"
            logger.warning(f"[{job_id}] Short content ({len(text)} chars) from {url} (adapter: {adapter_name})")
        
        # Save snapshot for debugging
        save_snapshot(job_id, url, html, text, error)
        
        return {
            "ok": bool(text),
            "text": text,
            "error": error or "",
            "job_id": job_id,
            "adapter": adapter_name,
        }
        
    except Exception as e:
        logger.error(f"[{job_id}] Failed to scrape {url}: {e}")
        return {
            "ok": False,
            "text": "",
            "error": f"network_error: {e}",
            "job_id": job_id,
            "adapter": "none",
        }


def deduplicate_jobs(job_objs: List[Dict]) -> List[Dict]:
    """
    Deduplicate jobs with same company + title by combining their locations.
    
    Args:
        job_objs: List of job objects
        
    Returns:
        Deduplicated list with combined locations
    """
    from collections import defaultdict
    
    # Group by (company, title)
    job_groups = defaultdict(list)
    for job in job_objs:
        key = (job["company"].lower().strip(), job["title"].lower().strip())
        job_groups[key].append(job)
    
    deduplicated = []
    duplicates_removed = 0
    
    for key, jobs in job_groups.items():
        if len(jobs) == 1:
            # No duplicates
            deduplicated.append(jobs[0])
        else:
            # Duplicates found - combine them
            duplicates_removed += len(jobs) - 1
            
            # Use the first job as base
            combined = jobs[0].copy()
            
            # Combine all locations
            all_locations = []
            for job in jobs:
                all_locations.extend(job.get("locations", []))
            combined["locations"] = list(set(all_locations))  # Remove duplicate locations
            
            # Use the longest JD text (in case some scraped better)
            longest_jd = max(jobs, key=lambda j: len(j.get("jd_text", "")))
            combined["jd_text"] = longest_jd["jd_text"]
            combined["scrape_ok"] = longest_jd["scrape_ok"]
            
            # Keep all URLs for reference (user can pick preferred location)
            all_urls = [job["apply_url"] for job in jobs]
            combined["apply_url"] = all_urls[0]  # Primary URL
            combined["all_urls"] = all_urls  # All URLs for different locations
            
            deduplicated.append(combined)
            
            logger.info(f"Deduplicated: {combined['company']} - {combined['title']} ({len(jobs)} locations → 1 listing)")
    
    if duplicates_removed > 0:
        logger.info(f"Deduplication complete: Removed {duplicates_removed} duplicates, {len(deduplicated)} unique jobs remain")
    
    return deduplicated


def scrape_jobs(raw_jobs: List[Dict]) -> List[Dict]:
    """
    Scrape job descriptions for a list of jobs.
    
    Args:
        raw_jobs: List of job dicts from GitHub API
        
    Returns:
        List of normalized job objects with JD text (deduplicated)
    """
    from app.services.listings import unix_to_date
    
    logger.info(f"Starting scrape for {len(raw_jobs)} jobs")
    job_objs = []
    
    for idx, job in enumerate(raw_jobs, 1):
        url = job.get("url", "")
        if not url:
            logger.warning(f"Job {idx} missing URL, skipping")
            continue
        
        logger.info(f"[{idx}/{len(raw_jobs)}] Scraping {url}")
        jd_info = fetch_job_description(url)
        
        job_objs.append({
            "title": job.get("title", "Unknown Title"),
            "company": job.get("company_name", "Unknown Company"),
            "locations": job.get("locations", []),
            "date_posted": unix_to_date(job.get("date_posted", 0)),
            "apply_url": url,
            "jd_text": jd_info["text"],
            "job_id": jd_info["job_id"],
            "scrape_ok": jd_info["ok"],
            "scrape_error": jd_info["error"],
        })
    
    success_count = sum(1 for j in job_objs if j["scrape_ok"])
    logger.info(f"Scraping complete: {success_count}/{len(job_objs)} successful")
    
    # Deduplicate jobs with same company + title
    job_objs = deduplicate_jobs(job_objs)
    
    return job_objs

