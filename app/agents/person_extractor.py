"""
Person Extractor Agent - Extract target person names from user query
"""

import logging
import json
from typing import Dict, Any
import google.generativeai as genai  # type: ignore
from app.integrations.llm import configure_gemini
from app.prompts.person import PERSON_EXTRACTION_PROMPT

logger = logging.getLogger(__name__)


class PersonExtractorAgent:
    """
    Extract target person names from user query with event context
    
    Determines if user wants:
    - Info about ALL event hosts
    - Info about SPECIFIC person(s)
    """
    
    def __init__(self):
        self.name = "PersonExtractorAgent"
    
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract person name(s) from query
        
        Args:
            state: Must contain user_query and event_context
            
        Returns:
            Updated state with target_people list
        """
        logger.info(f"[{self.name}] Extracting person names from query")
        
        user_query = state.get("user_query", "")
        event_context = state.get("event_context", {})
        
        # Validate event context exists
        if not event_context:
            state["error"] = "No event context found. Please search for events first."
            state["current_step"] = "extraction_failed"
            logger.error(f"[{self.name}] No event context available")
            return state
        
        # Build prompt with event context
        prompt = PERSON_EXTRACTION_PROMPT.format(
            query=user_query,
            event_name=event_context.get("event_name", "Unknown Event"),
            people_hosts=", ".join(event_context.get("people_hosts", [])) or "Unknown",
            company=event_context.get("company", "Unknown Company")
        )
        
        try:
            # Configure Gemini
            if not configure_gemini():
                state["error"] = "Gemini not configured"
                state["current_step"] = "extraction_failed"
                state["target_people"] = []
                logger.error(f"[{self.name}] Gemini not configured")
                return state
            
            # Use Gemini directly (synchronous)
            model = genai.GenerativeModel(
                'gemini-2.5-flash-lite',
                generation_config={"temperature": 0.1}
            )
            
            logger.info(f"[{self.name}] Calling Gemini to extract person names...")
            response = model.generate_content(prompt)
            response_text = response.text.strip()
            
            # Parse JSON from response
            # Try to extract JSON from markdown code blocks if present
            if "```json" in response_text:
                json_start = response_text.find("```json") + 7
                json_end = response_text.find("```", json_start)
                response_text = response_text[json_start:json_end].strip()
            elif "```" in response_text:
                json_start = response_text.find("```") + 3
                json_end = response_text.find("```", json_start)
                response_text = response_text[json_start:json_end].strip()
            
            result = json.loads(response_text)
            
            if result.get("target") == "all":
                # User wants info about all hosts
                state["target_people"] = event_context.get("people_hosts", [])
                logger.info(f"[{self.name}] Extracting info for ALL hosts ({len(state['target_people'])} people)")
            else:
                # User wants info about specific person(s)
                state["target_people"] = result.get("names", [])
                logger.info(f"[{self.name}] Extracting info for {len(state['target_people'])} specific person(s)")
            
            state["current_step"] = "extraction_complete"
            
        except Exception as e:
            logger.error(f"[{self.name}] Extraction failed: {e}")
            state["error"] = f"Failed to extract person names: {str(e)}"
            state["current_step"] = "extraction_failed"
            state["target_people"] = []
        
        return state

