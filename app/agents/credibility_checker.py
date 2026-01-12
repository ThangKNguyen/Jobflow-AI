"""
Credibility Checker Agent - Validate search results and generate comprehensive bios
"""

import logging
import os
from typing import Dict, Any
import google.generativeai as genai  # type: ignore
from app.integrations.llm import configure_gemini

logger = logging.getLogger(__name__)


class CredibilityCheckerAgent:
    """
    Validate search results and generate bios using Gemini
    
    Ensures search results are about the correct person in tech/AI industry
    Prevents matching wrong people (e.g., sports figures, celebrities)
    """
    
    def __init__(self):
        self.name = "CredibilityCheckerAgent"
        
        # Configure Gemini
        if not configure_gemini():
            logger.warning(f"[{self.name}] Gemini not configured")
        
        # Initialize Gemini 2.5 Flash Lite model
        self.model = genai.GenerativeModel(
            'gemini-2.5-flash-lite',
            generation_config={"temperature": 0.3}  # Balanced for accuracy and creativity
        )
    
    def _build_analysis_prompt(
        self, 
        person_name: str, 
        results: Dict[str, Any], 
        event_context: Dict[str, Any]
    ) -> str:
        """Build comprehensive analysis prompt for Gemini"""
        
        # Extract all Tavily data
        tavily_answer = results.get("answer", "")
        search_results = results.get("results", [])
        
        # Build detailed results summary
        sources_text = []
        for i, r in enumerate(search_results[:5], 1):  # Use top 5 results
            title = r.get("title", "")
            content = r.get("content", "")[:500]  # More content for better analysis
            url = r.get("url", "")
            sources_text.append(f"\nSource {i}:\nTitle: {title}\nContent: {content}\nURL: {url}")
        
        prompt = f"""You are analyzing search results about {person_name} from a tech/AI event.

Event Context:
- Event Name: {event_context.get('event_name', 'Unknown')}
- Company: {event_context.get('company', 'Unknown')}
- Event Type: Tech/AI industry event

Tavily AI Summary:
{tavily_answer or "Not available"}

Search Results:
{"".join(sources_text)}

Task:
1. First, determine if this is the CORRECT {person_name} (tech/AI professional, not athlete/celebrity/different person)
2. If correct, write a comprehensive 4-5 sentence professional bio including:
   - Current role and company
   - Areas of expertise/specialization
   - Notable achievements or contributions
   - Relevant background or education
   - Why they're relevant to tech/AI events

3. If INCORRECT person or no credible info, explain why (e.g., "Found {person_name} the baseball player, not tech professional")

Format your response as:
CREDIBLE: Yes/No
REASON: [If No, explain why. If Yes, leave blank]
BIO: [If credible, write comprehensive 4-5 sentence bio. If not credible, leave blank]

Be specific and detailed in the bio. Use information from ALL sources to create a complete picture."""
        
        return prompt
    
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze Tavily results with Gemini and generate comprehensive bios
        
        Args:
            state: Must contain search_results and event_context
            
        Returns:
            Updated state with validated_info dict
        """
        logger.info(f"[{self.name}] Analyzing search results with Gemini 2.5 Flash Lite")
        
        search_results = state.get("search_results", {})
        event_context = state.get("event_context", {})
        validated_info = {}
        
        for person_name, results in search_results.items():
            # Check if search had an error
            if "error" in results:
                validated_info[person_name] = f"❌ Search failed for {person_name}: {results['error']}"
                logger.warning(f"[{self.name}] Search error for {person_name}")
                continue
            
            # Check if we got any results
            if not results.get("results"):
                validated_info[person_name] = f"❌ No information found for {person_name}. Please specify their company or role for better results."
                logger.warning(f"[{self.name}] No results for {person_name}")
                continue
            
            try:
                # Build comprehensive analysis prompt
                prompt = self._build_analysis_prompt(person_name, results, event_context)
                
                # Analyze with Gemini 2.5 Flash Lite
                logger.info(f"[{self.name}] Analyzing {person_name} with Gemini...")
                response = self.model.generate_content(prompt)
                analysis = response.text.strip()
                
                # Parse response
                is_credible = "CREDIBLE: Yes" in analysis
                
                if is_credible:
                    # Extract bio from response
                    bio_start = analysis.find("BIO:")
                    if bio_start != -1:
                        bio = analysis[bio_start + 4:].strip()
                        if bio:
                            validated_info[person_name] = bio
                            logger.info(f"[{self.name}] ✅ Generated comprehensive bio for {person_name}")
                        else:
                            validated_info[person_name] = f"✅ {person_name} is verified, but detailed bio unavailable."
                            logger.warning(f"[{self.name}] Bio extraction failed for {person_name}")
                    else:
                        validated_info[person_name] = f"✅ {person_name} is verified, but bio extraction failed."
                        logger.warning(f"[{self.name}] Bio not found in response for {person_name}")
                else:
                    # Extract reason
                    reason_start = analysis.find("REASON:")
                    reason = "Information doesn't match tech/AI context"
                    if reason_start != -1:
                        reason_end = analysis.find("BIO:", reason_start)
                        if reason_end == -1:
                            reason_end = len(analysis)
                        reason = analysis[reason_start + 7:reason_end].strip()
                    
                    validated_info[person_name] = f"❌ No credible info for {person_name}. {reason}. Try specifying their company or role."
                    logger.warning(f"[{self.name}] {person_name} not credible: {reason}")
                
            except Exception as e:
                logger.error(f"[{self.name}] Analysis failed for {person_name}: {e}")
                validated_info[person_name] = f"❌ Failed to analyze {person_name}: {str(e)}"
        
        state["validated_info"] = validated_info
        state["current_step"] = "validation_complete"
        
        logger.info(f"[{self.name}] Analyzed {len(validated_info)} people")
        return state

