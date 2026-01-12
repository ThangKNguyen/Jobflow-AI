"""
Event Utilities
Helper functions for loading and filtering events
"""

import json
from typing import List, Dict, Any
from pathlib import Path


def load_events_json() -> List[Dict[str, Any]]:
    """
    Load events from events.json
    
    Returns:
        List of event dictionaries
    """
    events_path = Path(__file__).parent.parent.parent / "events" / "events.json"
    
    try:
        with open(events_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return data.get("events", [])
    except FileNotFoundError:
        raise FileNotFoundError(f"events.json not found at {events_path}")
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in events.json: {e}")


def fuzzy_location_match(query_location: str, event_location: str) -> bool:
    """
    Fuzzy match locations (Bay Area includes SF, Palo Alto, etc.)
    
    Args:
        query_location: User's search location (e.g., "bay area", "SF")
        event_location: Event's location field
        
    Returns:
        True if locations match (fuzzy or exact)
    """
    query_lower = query_location.lower().strip()
    event_lower = event_location.lower().strip()
    
    # Exact match
    if query_lower in event_lower or event_lower in query_lower:
        return True
    
    # Bay Area mapping
    bay_area_cities = [
        "san francisco", "sf", "palo alto", "mountain view", 
        "sunnyvale", "santa clara", "san jose", "oakland",
        "berkeley", "menlo park", "redwood city", "cupertino",
        "fremont", "hayward", "richmond", "milpitas"
    ]
    
    if "bay area" in query_lower or "bay" in query_lower:
        return any(city in event_lower for city in bay_area_cities)
    
    # NYC mapping
    nyc_terms = ["new york", "nyc", "manhattan", "brooklyn", "queens"]
    if any(term in query_lower for term in ["nyc", "new york"]):
        return any(term in event_lower for term in nyc_terms)
    
    # Check if query location is mentioned in event location
    query_words = query_lower.split()
    return any(word in event_lower for word in query_words if len(word) > 2)


def search_events_by_company(
    events: List[Dict[str, Any]], 
    company_name: str
) -> List[Dict[str, Any]]:
    """
    Search events where company appears in company_hosts or partner_companies
    
    Args:
        events: List of all events
        company_name: Company name to search for
        
    Returns:
        Filtered list of events
    """
    company_lower = company_name.lower().strip()
    matching_events = []
    
    for event in events:
        # Check company_hosts
        company_hosts = event.get("company_hosts", [])
        if any(company_lower in host.lower() for host in company_hosts):
            matching_events.append(event)
            continue
        
        # Check partner_companies
        partner_companies = event.get("partner_companies", [])
        if any(company_lower in partner.lower() for partner in partner_companies):
            matching_events.append(event)
            continue
    
    return matching_events


def search_events_by_location(
    events: List[Dict[str, Any]], 
    location: str
) -> List[Dict[str, Any]]:
    """
    Search events by location with fuzzy matching
    
    Args:
        events: List of all events
        location: Location to search for
        
    Returns:
        Filtered list of events
    """
    matching_events = []
    
    for event in events:
        event_location = event.get("location", "")
        if fuzzy_location_match(location, event_location):
            matching_events.append(event)
    
    return matching_events


def parse_event_date(date_str: str) -> tuple:
    """
    Parse event date string for comparison
    Returns (month, day) tuple for simple sorting
    
    Args:
        date_str: Date string (e.g., "January 20", "2026-06-09")
        
    Returns:
        (month, day) tuple, or (99, 99) if unparseable
    """
    import re
    
    # Month mapping
    months = {
        "january": 1, "jan": 1,
        "february": 2, "feb": 2,
        "march": 3, "mar": 3,
        "april": 4, "apr": 4,
        "may": 5,
        "june": 6, "jun": 6,
        "july": 7, "jul": 7,
        "august": 8, "aug": 8,
        "september": 9, "sep": 9, "sept": 9,
        "october": 10, "oct": 10,
        "november": 11, "nov": 11,
        "december": 12, "dec": 12
    }
    
    date_lower = date_str.lower()
    
    # Try "Month Day" format (e.g., "January 20")
    for month_name, month_num in months.items():
        if month_name in date_lower:
            # Extract day number
            day_match = re.search(r'\b(\d{1,2})\b', date_lower)
            if day_match:
                return (month_num, int(day_match.group(1)))
    
    # Try YYYY-MM-DD format
    iso_match = re.match(r'(\d{4})-(\d{2})-(\d{2})', date_lower)
    if iso_match:
        return (int(iso_match.group(2)), int(iso_match.group(3)))
    
    # If unparseable, return high values (sort to end)
    return (99, 99)

