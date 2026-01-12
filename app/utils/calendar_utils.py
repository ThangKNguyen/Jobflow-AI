"""
Google Calendar Integration Utilities

Generate Google Calendar URLs for adding events directly (no API needed)
"""

import re
from datetime import datetime, timedelta
from urllib.parse import quote
from typing import Dict, Any, Tuple


def parse_event_datetime(date_str: str, time_str: str) -> Tuple[str, str]:
    """
    Parse event date and time into Google Calendar format
    
    Args:
        date_str: Date like "2026-01-31" or "January 20"
        time_str: Time like "10:00 AM Jan 31 – 6:00 PM Feb 1 (EST)" or "5:30 PM - 8:30 PM PT"
        
    Returns:
        Tuple of (start_datetime, end_datetime) in format "20260131T100000"
    """
    try:
        # Parse the base date
        if "-" in date_str:
            # ISO format: "2026-01-31"
            base_date = datetime.strptime(date_str, "%Y-%m-%d")
        else:
            # Try to parse "January 20" format (assume current or next year)
            current_year = datetime.now().year
            try:
                base_date = datetime.strptime(f"{date_str} {current_year}", "%B %d %Y")
            except:
                # Fallback: assume next year
                base_date = datetime.strptime(f"{date_str} {current_year + 1}", "%B %d %Y")
        
        # Parse time string
        if not time_str:
            # No time specified, use all-day event (9 AM - 5 PM)
            start_datetime = base_date.replace(hour=9, minute=0)
            end_datetime = base_date.replace(hour=17, minute=0)
        else:
            # Parse time range
            if "–" in time_str or " - " in time_str:
                # Split on dash/en-dash
                time_str_normalized = time_str.replace("–", "-")
                parts = time_str_normalized.split("-")
                
                if len(parts) >= 2:
                    start_str = parts[0].strip()
                    end_str = parts[1].strip()
                    
                    # Extract times (e.g., "10:00 AM", "6:00 PM")
                    start_time_match = re.search(r'(\d{1,2}):(\d{2})\s*(AM|PM)', start_str, re.IGNORECASE)
                    end_time_match = re.search(r'(\d{1,2}):(\d{2})\s*(AM|PM)', end_str, re.IGNORECASE)
                    
                    if start_time_match:
                        hour = int(start_time_match.group(1))
                        minute = int(start_time_match.group(2))
                        am_pm = start_time_match.group(3).upper()
                        
                        if am_pm == "PM" and hour != 12:
                            hour += 12
                        elif am_pm == "AM" and hour == 12:
                            hour = 0
                        
                        start_datetime = base_date.replace(hour=hour, minute=minute)
                    else:
                        start_datetime = base_date.replace(hour=9, minute=0)
                    
                    if end_time_match:
                        hour = int(end_time_match.group(1))
                        minute = int(end_time_match.group(2))
                        am_pm = end_time_match.group(3).upper()
                        
                        if am_pm == "PM" and hour != 12:
                            hour += 12
                        elif am_pm == "AM" and hour == 12:
                            hour = 0
                        
                        # Check if end date is different (multi-day event)
                        if "Jan" in end_str and "Feb" in end_str:
                            # Multi-day event, add a day
                            end_datetime = base_date.replace(hour=hour, minute=minute) + timedelta(days=1)
                        else:
                            end_datetime = base_date.replace(hour=hour, minute=minute)
                    else:
                        end_datetime = start_datetime + timedelta(hours=2)
                else:
                    # Fallback
                    start_datetime = base_date.replace(hour=9, minute=0)
                    end_datetime = base_date.replace(hour=17, minute=0)
            else:
                # Single time, assume 2 hour duration
                start_datetime = base_date.replace(hour=9, minute=0)
                end_datetime = base_date.replace(hour=17, minute=0)
        
        # Format for Google Calendar: "20260131T100000"
        start_str = start_datetime.strftime("%Y%m%dT%H%M00")
        end_str = end_datetime.strftime("%Y%m%dT%H%M00")
        
        return start_str, end_str
        
    except Exception as e:
        # Fallback to all-day event
        fallback_date = datetime.now() + timedelta(days=7)
        start_str = fallback_date.strftime("%Y%m%dT090000")
        end_str = fallback_date.strftime("%Y%m%dT170000")
        return start_str, end_str


def generate_google_calendar_url(event: Dict[str, Any]) -> str:
    """
    Generate Google Calendar URL for an event (no API needed)
    
    Args:
        event: Event dict with event_name, date, time, location, description, link
        
    Returns:
        Google Calendar URL that opens with pre-filled event details
        
    Example:
        https://calendar.google.com/calendar/render?action=TEMPLATE&text=...
    """
    # Extract event details
    event_name = event.get("event_name", "Tech Event")
    description = event.get("description", "")
    location = event.get("location", "")
    date_str = event.get("date", "")
    time_str = event.get("time", "")
    link = event.get("link", "")
    registration = event.get("registration", "")
    ticket_price = event.get("ticket_price", "")
    
    # Parse dates and times
    start_datetime, end_datetime = parse_event_datetime(date_str, time_str)
    
    # Build comprehensive description
    description_parts = []
    
    if description:
        description_parts.append(description)
    
    if registration:
        description_parts.append(f"\nRegistration: {registration}")
    
    if ticket_price:
        description_parts.append(f"Price: {ticket_price}")
    
    if link:
        description_parts.append(f"\nEvent Link: {link}")
    
    full_description = "\n\n".join(description_parts)
    
    # Construct Google Calendar URL
    base_url = "https://calendar.google.com/calendar/render?action=TEMPLATE"
    
    params = [
        f"text={quote(event_name)}",
        f"dates={start_datetime}/{end_datetime}",
        f"details={quote(full_description[:1000])}",  # Limit to 1000 chars
        f"location={quote(location)}",
        "ctz=America/Los_Angeles"  # Default timezone
    ]
    
    calendar_url = base_url + "&" + "&".join(params)
    
    return calendar_url

