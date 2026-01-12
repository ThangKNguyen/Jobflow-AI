"""
Info Formatter Agent - Format person research results for user
"""

import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)


class InfoFormatterAgent:
    """
    Format person research results into user-friendly output
    
    Uses plain text format with visual separators (works in ASI:One chat)
    """
    
    def __init__(self):
        self.name = "InfoFormatterAgent"
    
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Format validated person info for display
        
        Args:
            state: Must contain validated_info and event_context
            
        Returns:
            Updated state with formatted_output string
        """
        logger.info(f"[{self.name}] Formatting person research results")
        
        validated_info = state.get("validated_info", {})
        event_context = state.get("event_context", {})
        
        # Handle no results
        if not validated_info:
            state["formatted_output"] = "❌ No information found for the requested people."
            state["current_step"] = "format_complete"
            logger.warning(f"[{self.name}] No validated info to format")
            return state
        
        # Build output with plain text separators
        lines = []
        
        # Header
        event_name = event_context.get("event_name", "the event")
        lines.append(f"👥 People from **{event_name}**:")
        lines.append("")
        
        # Format each person
        for i, (person_name, bio) in enumerate(validated_info.items(), 1):
            lines.append("━━━━━━━━━━━━━━━━━━━━━━━━")
            lines.append(f"{i}. {person_name}")
            lines.append("")
            lines.append(bio)
            lines.append("")
        
        # Footer tip
        lines.append("💡 Tip: For more specific results, try including the person's company or role in your query.")
        
        formatted_output = "\n".join(lines)
        
        state["formatted_output"] = formatted_output
        state["current_step"] = "format_complete"
        
        logger.info(f"[{self.name}] Formatted output successfully ({len(formatted_output)} chars)")
        return state

