"""
Introduction Message Generation Workflow
Uses Gemini to create personalized introduction messages
"""

import logging
from typing import Dict, Any
import google.generativeai as genai  # type: ignore
from app.integrations.llm import configure_gemini
from app.prompts.introduction import MESSAGE_GENERATION_PROMPT

logger = logging.getLogger(__name__)


class IntroductionWorkflow:
    """
    Manages introduction message generation
    
    Uses Gemini 2.5 Flash Lite to generate personalized messages
    in multiple formats (email, LinkedIn, general)
    """
    
    def __init__(self):
        self.name = "IntroductionWorkflow"
        
        # Configure Gemini
        if not configure_gemini():
            logger.warning(f"[{self.name}] Gemini not configured")
        
        # Initialize Gemini with higher temperature for creative writing
        self.model = genai.GenerativeModel(
            'gemini-2.5-flash-lite',
            generation_config={"temperature": 0.7}  # More creative for messages
        )
    
    def generate_message(
        self,
        person_name: str,
        person_bio: str,
        user_info: str,
        event_context: Dict[str, Any],
        format_type: str
    ) -> str:
        """
        Generate a single message in specified format
        
        Args:
            person_name: Name of person to contact
            person_bio: Their background from Tavily
            user_info: User's background/resume
            event_context: Event details
            format_type: "email", "linkedin", or "general"
            
        Returns:
            Generated message string
        """
        try:
            # Build prompt
            prompt = MESSAGE_GENERATION_PROMPT.format(
                person_name=person_name,
                person_bio=person_bio,
                user_info=user_info,
                event_name=event_context.get("event_name", "the event"),
                company=event_context.get("company", "Unknown Company"),
                format_type=format_type.upper()
            )
            
            logger.info(f"[{self.name}] Generating {format_type} message...")
            
            # Generate with Gemini
            response = self.model.generate_content(prompt)
            message = response.text.strip()
            
            logger.info(f"[{self.name}] ✅ Generated {format_type} message ({len(message)} chars)")
            return message
            
        except Exception as e:
            logger.error(f"[{self.name}] Failed to generate {format_type} message: {e}")
            return f"❌ Error generating {format_type} message: {str(e)}"
    
    def generate_all_formats(
        self,
        person_name: str,
        person_bio: str,
        user_info: str,
        event_context: Dict[str, Any]
    ) -> Dict[str, str]:
        """
        Generate messages in all three formats
        
        Returns:
            Dict with keys: "email", "linkedin", "general"
        """
        logger.info(f"[{self.name}] Generating introduction messages for {person_name}")
        
        formats = ["email", "linkedin", "general"]
        messages = {}
        
        for format_type in formats:
            messages[format_type] = self.generate_message(
                person_name=person_name,
                person_bio=person_bio,
                user_info=user_info,
                event_context=event_context,
                format_type=format_type
            )
        
        logger.info(f"[{self.name}] ✅ Generated all 3 message formats")
        return messages


# Module-level function for easy import
def run_introduction_workflow(
    person_name: str,
    person_bio: str,
    user_info: str,
    event_context: Dict[str, Any]
) -> Dict[str, str]:
    """
    Run introduction message generation workflow
    
    Args:
        person_name: Name of person to contact
        person_bio: Their background from Tavily research
        user_info: User's background information
        event_context: Event details (name, company, etc.)
        
    Returns:
        Dict with generated messages for each format
    """
    workflow = IntroductionWorkflow()
    return workflow.generate_all_formats(
        person_name=person_name,
        person_bio=person_bio,
        user_info=user_info,
        event_context=event_context
    )

