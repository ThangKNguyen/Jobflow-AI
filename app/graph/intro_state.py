"""
State definition for Introduction Message Generation workflow
"""

from typing import TypedDict, Optional, Dict, Any


class IntroductionState(TypedDict):
    """
    State for introduction message generation workflow
    
    Workflow: Collect User Info → Generate Messages (All Formats)
    """
    # Input
    user_query: str
    person_name: str
    person_bio: str
    tavily_data: Dict[str, Any]  # Raw Tavily search results
    event_context: Dict[str, Any]  # Event name, company, etc.
    
    # User info collection
    user_info: str
    user_info_collected: bool
    
    # Message generation
    message_format: str  # "email" | "linkedin" | "general" | "all"
    generated_messages: Dict[str, str]  # format -> message
    
    # Control
    current_step: str
    error: str

