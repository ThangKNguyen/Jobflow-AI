"""
State definition for Person Research workflow
"""

from typing import TypedDict, List, Dict, Any


class PersonResearchState(TypedDict):
    """
    State for person research workflow
    
    Workflow: Extract → Fetch (Tavily) → Validate (Gemini) → Format
    """
    # Input
    user_query: str
    event_context: Dict[str, Any]  # From storage: event_name, people_hosts, company
    
    # Processing
    target_people: List[str]  # Extracted person names
    search_results: Dict[str, Any]  # Tavily results per person
    validated_info: Dict[str, str]  # person_name -> validated bio
    
    # Output
    formatted_output: str
    
    # Control
    current_step: str
    error: str

