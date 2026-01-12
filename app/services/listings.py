"""
Service for fetching job listings from GitHub APIs.
"""
import requests
import logging
from typing import List, Dict
from datetime import datetime, UTC
import os
from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger(__name__)

NEW_GRAD_URL = os.getenv("NEW_GRAD")
INTERN_URL = os.getenv("INTERNSHIP")


def fetch_listings(list_url: str, last_n: int = 25) -> List[Dict]:
    """
    Fetch job listings from GitHub JSON endpoint.
    
    Args:
        list_url: URL to GitHub JSON file
        last_n: Number of most recent jobs to return
        
    Returns:
        List of job dictionaries from GitHub
        
    Raises:
        requests.RequestException: If fetch fails
        ValueError: If JSON format is unexpected
    """
    logger.info(f"Fetching {last_n} listings from {list_url}")
    
    try:
        resp = requests.get(list_url, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        
        if not isinstance(data, list):
            raise ValueError("Unexpected JSON format: expected a list")
        
        # GitHub repos append newest to the end, so take last N
        result = data[-last_n:] if len(data) > last_n else data
        logger.info(f"Successfully fetched {len(result)} listings")
        return result
        
    except requests.RequestException as e:
        logger.error(f"Failed to fetch listings: {e}")
        raise
    except ValueError as e:
        logger.error(f"Invalid JSON format: {e}")
        raise


def unix_to_date(ts: int) -> str:
    """
    Convert Unix timestamp to readable date string.
    
    Args:
        ts: Unix timestamp (epoch seconds)
        
    Returns:
        Formatted date string (e.g., "Nov 08, 2025")
    """
    try:
        dt = datetime.fromtimestamp(ts, UTC)
        return dt.strftime("%b %d, %Y")
    except Exception:
        return "Unknown date"


def get_url_by_track(track: str) -> str:
    """
    Get GitHub API URL for specified track.
    
    Args:
        track: Either "intern" or "new_grad"
        
    Returns:
        URL string
        
    Raises:
        ValueError: If track is invalid
    """
    if track == "intern":
        return INTERN_URL
    elif track == "new_grad":
        return NEW_GRAD_URL
    else:
        raise ValueError(f"Invalid track: {track}. Must be 'intern' or 'new_grad'")

