"""
Event Formatter Agent
Agent 3: Formats event results into user-friendly output
"""

import logging
from typing import Dict, Any, List
from datetime import datetime

logger = logging.getLogger(__name__)


class EventFormatterAgent:
    """
    Agent responsible for formatting ranked events into conversational output
    """
    
    def __init__(self):
        self.name = "EventFormatterAgent"
    
    def _format_date_nicely(self, date_str: str, time_str: str = "") -> str:
        """
        Format date and time into a more readable format.
        
        Args:
            date_str: Date in format "2026-01-31" or "January 20"
            time_str: Time in format "10:00 AM Jan 31 – 6:00 PM Feb 1 (EST)"
            
        Returns:
            Formatted string like "January 31, 2026. From 10:00 AM on Jan 31 to 6:00 PM on Feb 1 (EST)"
        """
        try:
            # Parse the date
            if "-" in date_str:
                # Format: "2026-01-31"
                date_obj = datetime.strptime(date_str, "%Y-%m-%d")
                formatted_date = date_obj.strftime("%B %d, %Y")  # "January 31, 2026"
            else:
                # Already in readable format like "January 20" - keep as is
                formatted_date = date_str
            
            # Format the time string if present
            if time_str:
                # Check if it contains a range (with – or -)
                if "–" in time_str or " - " in time_str:
                    # Multi-day or time range
                    # Clean up the format: "10:00 AM Jan 31 – 6:00 PM Feb 1 (EST)"
                    # → "From 10:00 AM on Jan 31 to 6:00 PM on Feb 1 (EST)"
                    time_str = time_str.replace("–", "to").replace(" - ", "to")
                    time_parts = time_str.split("to")
                    
                    if len(time_parts) == 2:
                        start_time = time_parts[0].strip()
                        end_time = time_parts[1].strip()
                        formatted_time = f"From {start_time} to {end_time}"
                    else:
                        formatted_time = time_str
                else:
                    # Single time
                    formatted_time = time_str
                
                return f"{formatted_date}. {formatted_time}"
            else:
                return formatted_date
                
        except Exception as e:
            logger.warning(f"[{self.name}] Date formatting failed: {e}, using original")
            # Fallback to original
            if time_str:
                return f"{date_str}, {time_str}"
            return date_str
    
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Format ranked events into user-friendly text
        
        Args:
            state: Current workflow state with ranked_events
            
        Returns:
            Updated state with formatted_output
        """
        ranked_events = state.get("ranked_events", [])
        search_term = state.get("search_term", "")
        query_type = state.get("query_type", "")
        error_message = state.get("error_message", "")
        
        logger.info(f"[{self.name}] Formatting {len(ranked_events)} events")
        
        # Handle error cases
        if error_message:
            state["formatted_output"] = f"❌ {error_message}"
            state["current_step"] = "format_complete"
            return state
        
        # Handle no results
        if len(ranked_events) == 0:
            if query_type == "location":
                state["formatted_output"] = (
                    f"🔍 I couldn't find any tech events in **{search_term}**.\n\n"
                    f"Try searching for a different location or check back later for new events!"
                )
            else:
                state["formatted_output"] = (
                    f"🔍 I couldn't find any events hosted by or partnered with **{search_term}**.\n\n"
                    f"Try searching for a different company or check out events by location!"
                )
            state["current_step"] = "format_complete"
            return state
        
        # Format successful results
        try:
            # Build intro message
            if query_type == "location":
                intro = f"🎉 Here are **{len(ranked_events)} awesome tech events** in **{search_term}**:\n\n"
            else:
                intro = f"🎉 Here are **{len(ranked_events)} tech events** by **{search_term}**:\n\n"
            
            # Format each event
            event_texts = []
            for i, event in enumerate(ranked_events, 1):
                event_text = self._format_single_event(i, event)
                event_texts.append(event_text)
            
            # Combine all with double newlines for better spacing
            formatted_output = intro + "\n\n".join(event_texts)
            
            # Add footer with tips
            formatted_output += "\n\n💡 **Tip**: Click the links to register and learn more about each event!"
            formatted_output += "\n\n📅 **Want to add an event to your Google Calendar?**"
            formatted_output += "\n\nReply with the event number (e.g., `2` or `Add event 1 to calendar`)"
            
            state["formatted_output"] = formatted_output
            state["current_step"] = "format_complete"
            
            logger.info(f"[{self.name}] Formatted output successfully ({len(formatted_output)} chars)")
            return state
            
        except Exception as e:
            logger.error(f"[{self.name}] Error formatting events: {e}")
            state["formatted_output"] = f"❌ Error formatting events: {str(e)}"
            state["current_step"] = "format_failed"
            return state
    
    def _format_single_event(self, index: int, event: Dict[str, Any]) -> str:
        """
        Format a single event into readable text with clean line-by-line structure.
        
        Args:
            index: Event number (1-indexed)
            event: Event dictionary
            
        Returns:
            Formatted event string
        """
        event_name = event.get("event_name", "Unnamed Event")
        company = event.get("company", "Unknown")
        partner_companies = event.get("partner_companies", [])
        people_hosts = event.get("people_hosts", [])
        date = event.get("date", "TBA")
        time = event.get("time", "")
        location = event.get("location", "Location TBA")
        description = event.get("description", "")
        link = event.get("link", "")
        registration = event.get("registration", "")
        ticket_price = event.get("ticket_price", "")
        
        # Build event block - use plain text with clear separators
        parts = []
        
        # Title (markdown header)
        parts.append(f"## {index}. {event_name}")
        parts.append("")  # Blank line after title
        
        # Host (main organizer)
        parts.append(f"**Host**: {company}")
        parts.append("")  # Blank line
        
        # Add individual hosts if any
        if people_hosts and len(people_hosts) > 0:
            people_str = ", ".join(people_hosts[:4])  # First 4 people
            if len(people_hosts) > 4:
                people_str += f" +{len(people_hosts) - 4} more"
            parts.append(f"**People Hosts**: {people_str}")
            parts.append("")  # Blank line
        
        # Add partners if any
        if partner_companies and len(partner_companies) > 0:
            partners_str = ", ".join(partner_companies[:3])  # First 3 partners
            if len(partner_companies) > 3:
                partners_str += f" +{len(partner_companies) - 3} more"
            parts.append(f"**Partners**: {partners_str}")
            parts.append("")  # Blank line
        
        # Date and location (formatted nicely)
        formatted_datetime = self._format_date_nicely(date, time)
        date_location_line = f"**Date and Location**: {formatted_datetime} 📍 at {location}"
        parts.append(date_location_line)
        parts.append("")  # Blank line
        
        # Registration info
        if registration:
            parts.append(f"**Registration**: {registration}")
            parts.append("")  # Blank line
        
        # Price
        if ticket_price:
            parts.append(f"**Price**: {ticket_price}")
            parts.append("")  # Blank line
        
        # Description (truncated)
        if description:
            description_snippet = description[:250].strip()
            if len(description) > 250:
                description_snippet += "..."
            parts.append(f"**Description**: {description_snippet}")
            parts.append("")  # Blank line
        
        # Link
        if link:
            parts.append(f"🔗 **Register**: {link}")
        
        # Join all parts with newlines
        return "\n".join(parts)

