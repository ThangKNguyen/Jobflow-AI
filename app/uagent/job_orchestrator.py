"""
JobFlow Orchestrator uAgent for Local Agent Inspector.

This agent receives ChatMessages from ASI:One, processes them through
the LangGraph workflow, and returns formatted results.

Architecture:
- ASI:One (user chat) → ChatMessage → This Orchestrator
- Orchestrator → LangGraph Workflow (existing Phase 6)
- Results → ChatMessage → ASI:One

Usage:
    python -m app.uagent.job_orchestrator
    
Then open the Local Agent Inspector URL from logs.
"""
# CRITICAL: Load environment variables FIRST, before any other imports
import os
from dotenv import load_dotenv
load_dotenv()

import json
import logging
import re
from typing import Dict, Any, Optional
from uuid import uuid4
from datetime import datetime, timedelta, UTC

from uagents import Agent, Context, Protocol  # type: ignore
from uagents.setup import fund_agent_if_low  # type: ignore
from uagents_core.contrib.protocols.chat import (  # type: ignore
    ChatAcknowledgement,
    ChatMessage,
    TextContent,
    EndSessionContent,
)
from pydantic import BaseModel

# Import existing LangGraph workflow (NO CHANGES needed to these)
from app.graph.workflow import run_workflow
from app.graph.state import create_initial_state

# Import event workflow
from app.graph.event_workflow import run_event_workflow

# Import person research workflow
from app.graph.person_workflow import run_person_workflow

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Suppress the mailbox polling 401 errors (they don't affect functionality)
class MailboxErrorFilter(logging.Filter):
    def filter(self, record):
        # Filter out the annoying 401 credential errors
        return "Failed to retrieve messages: 401" not in record.getMessage()

# Apply filter to the uagents loggers
logging.getLogger("jobflow_orchestrator").addFilter(MailboxErrorFilter())
logging.getLogger("uagents").addFilter(MailboxErrorFilter())


# ============================================================================
# Configuration
# ============================================================================

JOB_ORCHESTRATOR_SEED = os.getenv("JOB_ORCHESTRATOR_SEED")
ORCHESTRATOR_PORT = 8002

# Welcome message for greetings
WELCOME_MESSAGE = """👋 Hi! I'm your **JobFlow Agent**! 🚀

I help you with:

💼 **Job Search** - Find SWE jobs tailored to your resume

🎪 **Event Finder** - Discover tech events in your area

📅 **Calendar Integration** - Add events to Google Calendar with one click

✉️ **Introduction Generator** - Craft personalized messages to event hosts

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

**For Job Search:**
Tell me your track (intern/new_grad), target role (e.g., Full-stack Engineer, ML Engineer), work mode (remote/hybrid/on-site/none), locations (e.g., Bay Area, NYC), and paste your resume.

**For Events:**
Ask me things like:
• "Find tech events in the Bay Area"
• "Show me events Google is hosting"
• "Any hackathons coming up?"

**For Calendar:**
After viewing events, reply with the event number to get a Google Calendar link:
• "Add event 2 to calendar" or just "2"

**For Introductions:**
1. First, search for events
2. Then research a person: "Who is [name] from [company]?"
3. Request introduction: "I want to introduce myself to [name]"
4. Share your background (resume or summary)
5. Receive personalized messages in 3 formats (Email, LinkedIn, General)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

**Example:**
"Looking for full-stack intern roles, on-site in Bay Area. Resume: I'm a CS student at SJSU..."

Or just send JSON if you prefer!"""

# Greeting patterns (lowercase)
GREETING_WORDS = {"hi", "hello", "hey", "hola", "greetings", "sup", "yo", "howdy", "hiya"}

# Event query detection keywords
EVENT_KEYWORDS = {
    "event", "events", "conference", "conferences", "hackathon", "hackathons",
    "meetup", "meetups", "summit", "summits", "workshop", "workshops",
    "happening", "going on", "coming up"
}

# Help/capability question keywords
HELP_KEYWORDS = {
    "what do you do", "what can you do", "how does this work", "how do you work",
    "what are you", "who are you", "what is this", "explain", "help me",
    "what can you help", "what are your capabilities", "capabilities",
    "what features", "how to use", "instructions", "guide"
}


# ============================================================================
# Helper Functions
# ============================================================================

def is_greeting(text: str) -> bool:
    """Check if text is a simple greeting."""
    words = text.lower().strip().split()
    # Single word greeting or starts with greeting
    return len(words) <= 3 and any(w in GREETING_WORDS for w in words)


def is_help_query(text: str) -> bool:
    """Check if text is asking what the agent does or how it works."""
    text_lower = text.lower().strip()
    
    # Check for direct help keyword matches
    for keyword in HELP_KEYWORDS:
        if keyword in text_lower:
            return True
    
    # Check for question patterns about capabilities
    capability_patterns = [
        ("what", "you"), ("what", "can"), ("how", "work"), 
        ("explain", "this"), ("tell", "about"), ("show", "capabilities")
    ]
    
    for pattern in capability_patterns:
        if all(word in text_lower for word in pattern):
            return True
    
    return False


def is_person_research_query(text: str) -> bool:
    """
    Check if user is asking about event host/speaker information.
    
    Examples:
    - "Tell me about the hosts"
    - "Who is Sana Wajid?"
    - "Info about Kevin Brown from the event"
    - "Learn more about the speakers"
    
    Note: Uses word boundaries to avoid false positives like "hosting" matching "host"
    """
    text_lower = text.lower().strip()
    
    # Multi-word phrases (exact match)
    phrase_keywords = {
        "tell me about", "who is", "who are", "learn more about", 
        "find info", "info about", "more about", "background on", "details on"
    }
    
    # Single words requiring word boundaries to avoid partial matches
    # (e.g., "host" shouldn't match "hosting")
    import re
    word_keywords = [
        r"\bhosts?\b",      # host or hosts (but not hosting)
        r"\bspeakers?\b",   # speaker or speakers
        r"\bpeople\b",      # people
        r"\borganizers?\b", # organizer or organizers
        r"\bperson\b",      # person
        r"\bresearch\b"     # research (as a verb/noun)
    ]
    
    # Check phrase keywords
    for phrase in phrase_keywords:
        if phrase in text_lower:
            return True
    
    # Check word boundary keywords
    for pattern in word_keywords:
        if re.search(pattern, text_lower):
            return True
    
    return False


def is_introduction_request(text: str) -> bool:
    """
    Check if user wants to introduce themselves to someone.
    
    Examples:
    - "I want to introduce myself to Sana Wajid"
    - "Help me reach out to Kevin Brown"
    - "Write an introduction to Peter"
    - "Connect me with the host"
    """
    intro_keywords = {
        "introduce myself", "introduction to", "introduce me to",
        "reach out to", "connect with", "message to",
        "write introduction", "draft message", "contact",
        "write message to", "help me connect", "send message to",
        "introduction message", "reach out", "message for"
    }
    text_lower = text.lower().strip()
    return any(kw in text_lower for kw in intro_keywords)


def is_calendar_request(text: str) -> bool:
    """
    Check if user wants to add event to Google Calendar.
    
    Examples:
    - "Add event 2 to calendar"
    - "Add to calendar"
    - "2" (just the number after seeing events)
    - "Save event 1"
    """
    calendar_keywords = {
        "add to calendar", "add event", "calendar", "google calendar",
        "add to my calendar", "save to calendar", "save event",
        "add this to calendar", "put in calendar"
    }
    text_lower = text.lower().strip()
    
    # Check for calendar keywords
    if any(kw in text_lower for kw in calendar_keywords):
        return True
    
    # Also match just numbers (1-9) which could be event selection
    # But only if the text is VERY short (to avoid false positives)
    if len(text_lower) <= 3 and text_lower.isdigit():
        num = int(text_lower)
        if 1 <= num <= 9:
            return True
    
    return False


def classify_query_intent(text: str) -> str:
    """
    Use Gemini to classify user query intent.
    
    Returns:
        "greeting" | "help" | "event" | "job" | "unknown"
    """
    try:
        from app.integrations.llm import configure_gemini
        import google.generativeai as genai  # type: ignore
        
        if not configure_gemini():
            # Fallback to keyword-based if Gemini unavailable
            return "unknown"
        
        # Very short, focused prompt
        prompt = f"""Classify this user query into ONE category. Return ONLY the category name, nothing else.

Categories:
- greeting: Simple greetings like "hi", "hello", "hey"
- help: Asking what the agent does or how it works
- event: Looking for tech events, conferences, meetups, hackathons (by location or company)
- job: Looking for jobs/internships (has resume, role, locations, etc.)
- unknown: Unclear or doesn't fit above

User query: {text[:500]}

Category:"""

        model = genai.GenerativeModel('gemini-2.5-flash-lite')  # type: ignore
        response = model.generate_content(
            prompt,
            generation_config={"temperature": 0, "max_output_tokens": 10}
        )
        
        intent = response.text.strip().lower()
        
        # Validate response
        valid_intents = {"greeting", "help", "event", "job", "unknown"}
        if intent in valid_intents:
            logger.info(f"🎯 Query intent classified as: {intent}")
            return intent
        else:
            logger.warning(f"Invalid intent from LLM: {intent}, defaulting to job")
            return "job"  # Default to job search
            
    except Exception as e:
        logger.warning(f"Intent classification failed: {e}, defaulting to keyword-based")
        return "unknown"


def is_event_query(text: str) -> bool:
    """
    Check if text is asking about events.
    
    Must be specific to avoid false positives from job searches with resumes.
    """
    text_lower = text.lower().strip()
    
    # If text is very long (>200 chars), it's likely a job search with resume, not event query
    # Event queries are typically short and focused
    if len(text_lower) > 200:
        return False
    
    # Check first 100 characters (where query intent is usually stated)
    query_start = text_lower[:100]
    
    # Explicit event query patterns (strong indicators)
    event_query_patterns = [
        "find event", "show event", "search event", "looking for event",
        "find meet", "show meet", "any meet", "upcoming meet",
        "find conference", "show conference", "any conference",
        "find hackathon", "show hackathon", "any hackathon",
        "event in", "event at", "events in", "events at",
        "meetup in", "meetup at", "meetups in", "meetups at",
        "what event", "which event", "tell me about event"
    ]
    
    # Check if any explicit pattern matches in the query start
    for pattern in event_query_patterns:
        if pattern in query_start:
            return True
    
    # Check for company + event combination (e.g., "Google events", "events by Google")
    has_event_keyword = any(keyword in query_start for keyword in ["event", "events", "meetup", "meetups", "conference", "hackathon"])
    has_company_context = any(word in query_start for word in ["google", "microsoft", "fetch", "mongodb", "meta", "hosting", "hosted by"])
    
    if has_event_keyword and has_company_context:
        return True
    
    # Default to False - prioritize job search
    return False


def extract_event_params_with_llm(text: str) -> Optional[Dict[str, Any]]:
    """
    Use Gemini to extract event search parameters from natural language.
    
    Args:
        text: User's natural language query
        
    Returns:
        Dict with query_type and search_term, or None if extraction fails
    """
    try:
        from app.integrations.llm import configure_gemini
        from app.prompts.events import EXTRACT_EVENT_PARAMS_PROMPT
        import google.generativeai as genai  # type: ignore
        
        if not configure_gemini():
            return None
        
        prompt = f"""{EXTRACT_EVENT_PARAMS_PROMPT}

User Query: {text}

Extract and return JSON only."""
        
        model = genai.GenerativeModel(  # type: ignore
            'gemini-2.5-flash',
            generation_config={"response_mime_type": "application/json", "temperature": 0}
        )
        response = model.generate_content(prompt)
        result = json.loads(response.text)
        
        logger.info(f"✅ Extracted event params: {result}")
        return result
    except Exception as e:
        logger.warning(f"Event param extraction failed: {e}")
        return None


def parse_natural_language(text: str) -> Optional[Dict[str, Any]]:
    """
    Use Gemini to extract job search params from natural language.
    Token-efficient: ~200 input tokens, ~100 output tokens.
    """
    try:
        from app.integrations.llm import configure_gemini
        import google.generativeai as genai  # type: ignore
        
        if not configure_gemini():
            return None
        
        # Short, focused prompt
        prompt = f"""Extract job search params from this text. Return JSON only.

Text: {text[:1500]}

JSON format:
{{"track":"intern or new_grad","target_role":"exact role name","work_mode":"remote/hybrid/on-site/none","locations":["list"],"top_n":1-5,"resume_text":"resume if provided or null"}}

CRITICAL RULES - NEVER RETURN NULL:
- Extract EXACT target role (e.g., "ML Engineer", "Frontend Engineer", "Full-stack Engineer")
- Look for patterns like "Target role: X", "Track: X", "Work Mode: X", "Locations: X"
- If track not specified, return "intern" (NEVER null)
- If work_mode is "any" or "none", return "none" (NEVER null)
- If top_n not specified, return 5 (NEVER null)
- If locations not specified, return empty array [] (NEVER null)
- If target_role not clear, return "Software Engineer" (NEVER null)
- ONLY resume_text can be null
- Extract full resume text if provided (usually long text with skills, experience, education)
- IMPORTANT: Do NOT default to "Software Engineer" unless role is truly unclear - extract the actual role specified!

ALWAYS return valid values, NEVER use null except for resume_text."""

        model = genai.GenerativeModel(  # type: ignore
            'gemini-2.5-flash-lite',
            generation_config={"response_mime_type": "application/json", "temperature": 0}
        )
        response = model.generate_content(prompt)
        result = json.loads(response.text)
        
        # Log what was extracted
        logger.info(f"✅ NL Parsing extracted: track={result.get('track')}, role={result.get('target_role')}, work_mode={result.get('work_mode')}")
        
        return result
    except Exception as e:
        logger.warning(f"NL parsing failed: {e}")
        return None


# ============================================================================
# Request Model
# ============================================================================

class JobSearchRequest(BaseModel):
    """
    Job search parameters extracted from user message.
    
    This can be sent as JSON in the TextContent of a ChatMessage.
    """
    track: str = "intern"  # "intern" or "new_grad"
    target_role: str = "Software Engineer"
    work_mode: str = "none"  # "remote", "hybrid", "on-site", "none"
    locations: list[str] = []
    top_n: int = 5
    resume_text: Optional[str] = None


# ============================================================================
# Validation Functions
# ============================================================================

def validate_job_params(job_request: JobSearchRequest) -> Optional[str]:
    """
    Validate job search parameters and return error message if incomplete.
    
    Returns:
        None if valid, error message string if invalid
    """
    # Check if track is valid
    if job_request.track not in ["intern", "new_grad"]:
        return "❓ **I need more details for your job search!**\n\n**Please specify:**\n• **Track**: 'intern' or 'new_grad'\n• **Target role**: e.g., 'Full-stack Engineer', 'ML Engineer'\n• **Work mode**: remote, hybrid, on-site, or any\n• **Locations**: e.g., 'Bay Area', 'NYC' (optional)\n• **Resume text**: Paste your resume so I can match you better!\n\n**Example:**\n'Find me intern full-stack roles, remote, show me 5 jobs. Resume: I'm a CS student at SJSU with Python, React experience...'"
    
    # Check if role is too generic
    if not job_request.target_role or len(job_request.target_role) < 3:
        return "❓ **What type of role are you looking for?**\n\n**Please tell me:**\n• **Target role**: e.g., 'Software Engineer', 'Data Scientist', 'Frontend Developer'\n• **Track**: intern or new_grad\n• **Work mode**: remote, hybrid, on-site, or any\n• **Locations**: (optional)\n• **Your resume**: Paste it so I can find the best matches!\n\n**Example:**\n'Looking for new_grad backend engineer roles, hybrid in SF. Resume: [your experience]'"
    
    # Check if resume is provided (highly recommended)
    if not job_request.resume_text or len(job_request.resume_text) < 50:
        return "💡 **Tip: For better results, please include your resume!**\n\nI can find much better job matches if you tell me about:\n• Your skills (languages, frameworks, tools)\n• Your experience (internships, projects)\n• Your education\n\nJust paste your resume text after your search criteria!\n\n**Example:**\n'Find intern roles, remote, 5 jobs. Resume: CS student at SJSU, Python, React, FastAPI, Docker...'"
    
    return None


def validate_event_params(event_params: Optional[Dict[str, Any]]) -> Optional[str]:
    """
    Validate event search parameters and return error message if unclear.
    
    Returns:
        None if valid, error message string if invalid
    """
    if not event_params:
        return "❓ **I need more details for your event search!**\n\n**Try asking:**\n• 'Find tech events in the Bay Area'\n• 'Show me events Google is hosting'\n• 'Any hackathons in San Francisco?'\n• 'MongoDB meetups near me'\n\n**I can search by:**\n• **Location** (e.g., Bay Area, SF, Remote)\n• **Company** (e.g., Google, Fetch.ai, MongoDB)"
    
    query_type = event_params.get("query_type")
    search_term = event_params.get("search_term", "")
    
    # Check if we have clear parameters
    if not query_type or not search_term or len(search_term) < 2:
        return "❓ **I need more details for your event search!**\n\n**Try asking:**\n• 'Find tech events in the Bay Area'\n• 'Show me events Google is hosting'\n• 'Any hackathons in San Francisco?'\n• 'MongoDB meetups near me'\n\n**I can search by:**\n• **Location** (e.g., Bay Area, SF, Remote)\n• **Company** (e.g., Google, Fetch.ai, MongoDB)"
    
    return None


# ============================================================================
# Create Orchestrator Agent
# ============================================================================

job_orchestrator = Agent(
    name="jobflow_orchestrator",
    seed=JOB_ORCHESTRATOR_SEED,
    port=ORCHESTRATOR_PORT,
    mailbox=True,
    # endpoint=[f"http://127.0.0.1:{ORCHESTRATOR_PORT}/submit"],
    network="testnet",
)

logger.info(f"Created JobFlow Orchestrator Agent")
logger.info(f"Address: {job_orchestrator.address}")


# ============================================================================
# Chat Protocol (Required for ASI:One to discover this agent)
# ============================================================================

# Match the exact protocol name/version that ASI:One expects
chat_proto = Protocol(name="AgentChatProtocol", version="0.3.0")
@chat_proto.on_message(ChatAcknowledgement)
async def handle_ack(ctx: Context, sender: str, msg: ChatAcknowledgement):
    pass


# ============================================================================
# Startup Event
# ============================================================================

@job_orchestrator.on_event("startup")
async def startup(ctx: Context):
    """Log agent information on startup."""
    ctx.logger.info("=" * 70)
    ctx.logger.info("🚀 JobFlow Orchestrator uAgent Starting Up")
    ctx.logger.info("=" * 70)
    ctx.logger.info(f"Agent Name: {ctx.agent.name}")
    ctx.logger.info(f"Agent Address: {ctx.agent.address}")
    ctx.logger.info(f"Port: {ORCHESTRATOR_PORT}")
    ctx.logger.info(f"Mailbox: Enabled (ready for ASI:One)")
    ctx.logger.info("=" * 70)
    ctx.logger.info("📡 Waiting for ChatMessages from ASI:One...")
    ctx.logger.info("👀 Watch the Local Agent Inspector for message flow!")
    ctx.logger.info("=" * 70)
    
    # Funding is handled at module level before run()


# ============================================================================
# ChatMessage Handler (Main Logic)
# ============================================================================

@chat_proto.on_message(ChatMessage)
async def handle_chat_message(ctx: Context, sender: str, msg: ChatMessage):
    """
    Handle incoming ChatMessage from ASI:One.
    
    Flow:
    1. Send acknowledgement (required by Chat Protocol)
    2. Extract user query from TextContent
    3. Parse job search parameters (JSON or use defaults)
    4. Create LangGraph initial state
    5. Run workflow (existing Phase 6 - fetches, scrapes, scores jobs)
    6. Format results as natural language
    7. Send response ChatMessage with EndSessionContent
    
    Args:
        ctx: Agent context
        sender: Sender address (ASI:One or test client)
        msg: ChatMessage containing user request
    """
    ctx.logger.info("=" * 70)
    ctx.logger.info(f"📨 Received ChatMessage from {sender[:20]}...")
    ctx.logger.info(f"Message ID: {msg.msg_id}")
    ctx.logger.info("=" * 70)
    
    # ========================================================================
    # STEP 1: Send Acknowledgement (required by Chat Protocol)
    # ========================================================================
    ack = ChatAcknowledgement(
        timestamp="",  # type: ignore
        acknowledged_msg_id=msg.msg_id,
    )
    await ctx.send(sender, ack)
    ctx.logger.info("✅ Sent ChatAcknowledgement")
    
    # ========================================================================
    # STEP 2: Extract TextContent from message
    # ========================================================================
    user_text = None
    for content_item in msg.content:
        if isinstance(content_item, TextContent):
            user_text = content_item.text
            break
    
    if not user_text:
        ctx.logger.error("❌ No TextContent found in ChatMessage")
        error_response = ChatMessage(
            timestamp="",  # type: ignore
            msg_id=uuid4(),
            content=[
                TextContent(type="text", text="Error: No text content provided in your message. Please send a job search request."),
                EndSessionContent(type="end-session"),
            ],
        )
        await ctx.send(sender, error_response)
        return
    
    ctx.logger.info(f"📝 User query: {user_text[:200]}...")
    
    # ========================================================================
    # STEP 3: Check for Special Requests (before LLM classification)
    # ========================================================================
    
    # Check for calendar request FIRST (specific pattern, easy to detect)
    if is_calendar_request(user_text):
        ctx.logger.info("📅 Calendar request detected (pre-classification)")
        
        # Load event context
        event_storage = ctx.storage.get(f"event_context_{sender}")
        
        if not event_storage:
            ctx.logger.warning("⚠️ No event context for calendar request")
            no_events_response = ChatMessage(
                timestamp="",  # type: ignore
                msg_id=uuid4(),
                content=[
                    TextContent(
                        type="text",
                        text="❌ **No recent events found.**\n\nPlease search for events first:\n\nExample: `Find events by Fetch.ai`"
                    ),
                ],
            )
            await ctx.send(sender, no_events_response)
            return
        
        # Extract event number from query
        event_number = None
        digits = re.findall(r'\d+', user_text)
        if digits:
            event_number = int(digits[0])
        
        if not event_number:
            ctx.logger.warning("⚠️ No event number found in calendar request")
            invalid_response = ChatMessage(
                timestamp="",  # type: ignore
                msg_id=uuid4(),
                content=[
                    TextContent(
                        type="text",
                        text="❌ **Please specify which event number to add.**\n\nExample: `Add event 2 to calendar` or just `2`"
                    ),
                ],
            )
            await ctx.send(sender, invalid_response)
            return
        
        # Get events from storage
        events_data = event_storage.get("events", [])
        
        if event_number < 1 or event_number > len(events_data):
            ctx.logger.warning(f"⚠️ Event number {event_number} out of range")
            out_of_range_response = ChatMessage(
                timestamp="",  # type: ignore
                msg_id=uuid4(),
                content=[
                    TextContent(
                        type="text",
                        text=f"❌ **Invalid event number: {event_number}**\n\nPlease choose between 1 and {len(events_data)}"
                    ),
                ],
            )
            await ctx.send(sender, out_of_range_response)
            return
        
        # Get the selected event
        selected_event = events_data[event_number - 1]
        event_name = selected_event.get("event_name", "Event")
        
        ctx.logger.info(f"✅ Generating Google Calendar link for: {event_name}")
        
        try:
            # Generate Google Calendar URL
            from app.utils.calendar_utils import generate_google_calendar_url
            
            calendar_url = generate_google_calendar_url(selected_event)
            
            # Format response
            response_parts = [
                f"📅 **Add '{event_name}' to Google Calendar**",
                "",
                "Click the link below to add this event to your calendar:",
                "",
                f"🔗 {calendar_url}",
                "",
                "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
                "",
                "💡 **How it works:**",
                "1. Click the link above",
                "2. Google Calendar opens with event details pre-filled",
                "3. Click 'Save' to add it to your calendar",
                "",
                "✅ Works with any Google account!"
            ]
            
            calendar_response = ChatMessage(
                timestamp="",  # type: ignore
                msg_id=uuid4(),
                content=[
                    TextContent(type="text", text="\n".join(response_parts)),
                    EndSessionContent(type="end-session"),
                ],
            )
            
            await ctx.send(sender, calendar_response)
            ctx.logger.info(f"✅ Sent Google Calendar link for event {event_number}")
            return
            
        except Exception as e:
            ctx.logger.exception(f"❌ Calendar URL generation failed: {e}")
            error_response = ChatMessage(
                timestamp="",  # type: ignore
                msg_id=uuid4(),
                content=[
                    TextContent(
                        type="text",
                        text=f"❌ Failed to generate calendar link: {str(e)}\n\nPlease try again."
                    ),
                    EndSessionContent(type="end-session"),
                ],
            )
            await ctx.send(sender, error_response)
            return
    
    # ========================================================================
    # STEP 4: Classify Query Intent (Using LLM)
    # ========================================================================
    
    # Use Gemini to classify the query intent
    intent = classify_query_intent(user_text)
    
    # Route based on intent
    if intent == "greeting":
        ctx.logger.info("👋 Greeting detected, sending welcome message")
        welcome_response = ChatMessage(
            timestamp="",  # type: ignore
            msg_id=uuid4(),
            content=[
                TextContent(type="text", text=WELCOME_MESSAGE),
            ],
        )
        await ctx.send(sender, welcome_response)
        return
    
    elif intent == "help":
        ctx.logger.info("❓ Help query detected, explaining capabilities")
        help_response = ChatMessage(
            timestamp="",  # type: ignore
            msg_id=uuid4(),
            content=[
                TextContent(type="text", text=WELCOME_MESSAGE),
            ],
        )
        await ctx.send(sender, help_response)
        return
    
    # Check for introduction request OR if user is in intro flow
    pending_intro = ctx.storage.get(f"pending_intro_{sender}")
    
    # Check if user is selecting format (Step 3: format selection)
    if pending_intro and pending_intro.get("user_info_provided") and not pending_intro.get("format_selected"):
        ctx.logger.info("🎯 Format selection detected")
        
        # Parse user's format choice
        user_choice = user_text.lower().strip()
        
        # Map choice to format
        format_type = None
        if "a" in user_choice or "email" in user_choice:
            format_type = "email"
        elif "b" in user_choice or "linkedin" in user_choice:
            format_type = "linkedin"
        elif "c" in user_choice or "general" in user_choice:
            format_type = "general"
        
        if not format_type:
            # Invalid choice, ask again
            ctx.logger.warning(f"⚠️ Invalid format choice: {user_text}")
            invalid_response = ChatMessage(
                timestamp="",  # type: ignore
                msg_id=uuid4(),
                content=[
                    TextContent(
                        type="text",
                        text="❌ **Invalid choice!**\n\nPlease reply with:\n• **A** for Email format\n• **B** for LinkedIn format\n• **C** for General format"
                    ),
                ],
            )
            await ctx.send(sender, invalid_response)
            return
        
        ctx.logger.info(f"✅ User selected: {format_type}")
        
        try:
            # Generate ONLY the selected format
            from app.graph.intro_workflow import IntroductionWorkflow
            
            workflow = IntroductionWorkflow()
            message = workflow.generate_message(
                person_name=pending_intro["person_name"],
                person_bio=pending_intro["person_bio"],
                user_info=pending_intro["user_info"],
                event_context=pending_intro["event_context"],
                format_type=format_type
            )
            
            # Format response
            format_emoji = {"email": "📧", "linkedin": "💼", "general": "📝"}
            format_name = {"email": "EMAIL", "linkedin": "LINKEDIN", "general": "GENERAL"}
            
            response_parts = [
                f"{format_emoji[format_type]} **Your {format_name[format_type]} Introduction to {pending_intro['person_name']}**",
                "",
                "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
                "",
                message,
                "",
                "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
                "",
                "💡 **Tip**: Feel free to personalize this message further before sending!"
            ]
            
            response_text = "\n".join(response_parts)
            
            # Clear pending intro
            ctx.storage.set(f"pending_intro_{sender}", None)  # type: ignore
            
            ctx.logger.info(f"✅ Generated {format_type} message ({len(message)} chars)")
            
            intro_response = ChatMessage(
                timestamp="",  # type: ignore
                msg_id=uuid4(),
                content=[
                    TextContent(type="text", text=response_text),
                    EndSessionContent(type="end-session"),
                ],
            )
            await ctx.send(sender, intro_response)
            return
            
        except Exception as e:
            ctx.logger.exception(f"❌ Introduction generation failed: {e}")
            error_response = ChatMessage(
                timestamp="",  # type: ignore
                msg_id=uuid4(),
                content=[
                    TextContent(
                        type="text",
                        text=f"❌ Failed to generate introduction message: {str(e)}\n\nPlease try again."
                    ),
                    EndSessionContent(type="end-session"),
                ],
            )
            await ctx.send(sender, error_response)
            return
    
    # Check if user is providing info (Step 2: user info input)
    if pending_intro and not pending_intro.get("user_info_provided"):
        user_info = user_text
        
        ctx.logger.info(f"📝 Received user info ({len(user_info)} chars), asking for format selection...")
        
        # Store user info and update state
        pending_intro["user_info"] = user_info
        pending_intro["user_info_provided"] = True
        pending_intro["format_selected"] = False
        ctx.storage.set(f"pending_intro_{sender}", pending_intro)
        
        # Ask for format selection
        from app.prompts.introduction import ASK_FORMAT_SELECTION_MESSAGE
        
        format_selection_response = ChatMessage(
            timestamp="",  # type: ignore
            msg_id=uuid4(),
            content=[
                TextContent(type="text", text=ASK_FORMAT_SELECTION_MESSAGE),
            ],
        )
        await ctx.send(sender, format_selection_response)
        return
    
    # Check for introduction request (Step 1: initial request)
    if is_introduction_request(user_text):
        ctx.logger.info("✉️ Introduction request detected")
        
        # First time - ask for user info
        # Load last person research
        person_research = ctx.storage.get(f"last_person_research_{sender}")
        
        if not person_research:
            ctx.logger.warning("⚠️ No person research found for introduction")
            no_research_response = ChatMessage(
                timestamp="",  # type: ignore
                msg_id=uuid4(),
                content=[
                    TextContent(
                        type="text",
                        text="❌ **Please research a person first before requesting an introduction.**\n\n**Example flow:**\n1. Search for events: `Find events by Fetch.ai`\n2. Research a person: `Who is Sana Wajid from fetch.ai`\n3. Request introduction: `I want to introduce myself to Sana Wajid`"
                    ),
                ],
            )
            await ctx.send(sender, no_research_response)
            return
        
        # Check if research is recent (within 1 hour)
        try:
            stored_time = datetime.fromisoformat(person_research.get("timestamp", ""))
            time_elapsed = datetime.now(UTC) - stored_time
            
            if time_elapsed > timedelta(hours=1):
                ctx.logger.warning("⚠️ Person research expired (>1 hour old)")
                expired_response = ChatMessage(
                    timestamp="",  # type: ignore
                    msg_id=uuid4(),
                    content=[
                        TextContent(
                            type="text",
                            text="❌ **Person research expired** (older than 1 hour).\n\nPlease research the person again:\nExample: `Who is Sana Wajid from fetch.ai`"
                        ),
                    ],
                )
                await ctx.send(sender, expired_response)
                return
        except Exception as e:
            ctx.logger.error(f"Error checking person research timestamp: {e}")
        
        # Store pending intro request
        pending_intro = {
            "person_name": person_research["person_name"],
            "person_bio": person_research["person_bio"],
            "event_context": person_research["event_context"],
            "user_info_provided": False,
            "timestamp": datetime.now(UTC).isoformat()
        }
        ctx.storage.set(f"pending_intro_{sender}", pending_intro)
        
        ctx.logger.info(f"✅ Pending intro for {person_research['person_name']}, asking for user info")
        
        # Ask for user info
        from app.prompts.introduction import ASK_USER_INFO_MESSAGE
        
        ask_response = ChatMessage(
            timestamp="",  # type: ignore
            msg_id=uuid4(),
            content=[
                TextContent(type="text", text=ASK_USER_INFO_MESSAGE),
            ],
        )
        await ctx.send(sender, ask_response)
        return
    
    # ========================================================================
    # EVENT QUERY - Check this BEFORE person research to avoid false positives
    # ========================================================================
    elif intent == "event":
        ctx.logger.info("🎪 Event query detected, routing to event workflow")
        
        # Extract and validate event parameters
        event_params = extract_event_params_with_llm(user_text)
        validation_error = validate_event_params(event_params)
        
        if validation_error:
            ctx.logger.warning(f"⚠️ Event query unclear: {user_text[:50]}")
            clarification_response = ChatMessage(
                timestamp="",  # type: ignore
                msg_id=uuid4(),
                content=[
                    TextContent(type="text", text=validation_error),
                ],
            )
            await ctx.send(sender, clarification_response)
            return
        
        # At this point event_params is guaranteed to be valid Dict
        await handle_event_query(ctx, sender, user_text, event_params)  # type: ignore
        return
    
    # ========================================================================
    # PERSON RESEARCH - Check after event routing to avoid "hosting" false positives
    # ========================================================================
    if is_person_research_query(user_text):
        ctx.logger.info("👤 Person research query detected")
        
        # Load event context from storage
        event_storage = ctx.storage.get(f"event_context_{sender}")
        
        if not event_storage:
            ctx.logger.warning("⚠️ No event context found for person research")
            no_context_response = ChatMessage(
                timestamp="",  # type: ignore
                msg_id=uuid4(),
                content=[
                    TextContent(
                        type="text",
                        text="❌ No recent event search found.\n\nPlease search for events first, then ask about the people hosting them.\n\nExample: \"Find events by Fetch.ai\" → then \"Tell me about the hosts\""
                    ),
                ],
            )
            await ctx.send(sender, no_context_response)
            return
        
        # Check if context is recent (within 1 hour)
        try:
            stored_time = datetime.fromisoformat(event_storage.get("timestamp", ""))
            time_elapsed = datetime.now(UTC) - stored_time
            
            if time_elapsed > timedelta(hours=1):
                ctx.logger.warning("⚠️ Event context expired (>1 hour old)")
                # Clear expired context by overwriting with None
                ctx.storage.set(f"event_context_{sender}", None)  # type: ignore
                expired_response = ChatMessage(
                    timestamp="",  # type: ignore
                    msg_id=uuid4(),
                    content=[
                        TextContent(
                            type="text",
                            text="❌ Event context expired (older than 1 hour).\n\nPlease search for events again, then ask about the people."
                        ),
                    ],
                )
                await ctx.send(sender, expired_response)
                return
        except Exception as e:
            ctx.logger.error(f"Error checking event context timestamp: {e}")
        
        # Get events from storage
        events_data = event_storage.get("events", [])
        if not events_data or len(events_data) == 0:
            ctx.logger.warning("⚠️ No event data in storage")
            no_data_response = ChatMessage(
                timestamp="",  # type: ignore
                msg_id=uuid4(),
                content=[
                    TextContent(
                        type="text",
                        text="❌ No event data available. Please search for events first."
                    ),
                ],
            )
            await ctx.send(sender, no_data_response)
            return
        
        # Find the right event based on the person mentioned in the query
        event_context = None
        user_text_lower = user_text.lower()
        
        # Strategy 1: Try to match BOTH event name AND person name (most specific)
        for event in events_data:
            event_name_lower = event.get("event_name", "").lower()
            people_hosts = event.get("people_hosts", [])
            
            # Check if event name keywords are in query
            event_keywords = event_name_lower.split()[:3]  # First 3 words of event name
            event_match = any(keyword in user_text_lower for keyword in event_keywords if len(keyword) > 3)
            
            if event_match and people_hosts:
                # Check if any host name is also in the query
                for host_name in people_hosts:
                    if host_name.lower() in user_text_lower:
                        event_context = event
                        ctx.logger.info(f"✅ Matched person + event name: {event.get('event_name', 'Unknown')}")
                        break
            if event_context:
                break
        
        # Strategy 2: Match person name only (if strategy 1 didn't find anything)
        if not event_context:
            for event in events_data:
                people_hosts = event.get("people_hosts", [])
                if people_hosts:
                    # Check if any host name is in the user's query
                    for host_name in people_hosts:
                        if host_name.lower() in user_text_lower:
                            event_context = event
                            ctx.logger.info(f"✅ Matched person to event: {event.get('event_name', 'Unknown')}")
                            break
                if event_context:
                    break
        
        # Fallback: if no match found, use the first event with people_hosts
        if not event_context:
            for event in events_data:
                if event.get("people_hosts"):
                    event_context = event
                    ctx.logger.info(f"✅ Using first event with hosts: {event.get('event_name', 'Unknown')}")
                    break
        
        # Final fallback: use first event
        if not event_context:
            event_context = events_data[0]
            ctx.logger.info(f"✅ Using first event (no hosts found): {event_context.get('event_name', 'Unknown')}")
        
        # Run person research workflow
        try:
            person_result = run_person_workflow(user_text, event_context)
            
            ctx.logger.info(f"✅ Person research complete: {len(person_result)} chars")
            
            # Extract person name from event_context people_hosts or user query
            person_name = "Unknown"
            people_hosts = event_context.get("people_hosts", [])
            if people_hosts:
                # Find which person was queried based on name in user_text
                for host_name in people_hosts:
                    if host_name.lower() in user_text.lower():
                        person_name = host_name
                        break
                # Fallback to first host if no match
                if person_name == "Unknown" and people_hosts:
                    person_name = people_hosts[0]
            
            # Store person research results for introduction generation
            person_research_storage = {
                "timestamp": datetime.now(UTC).isoformat(),
                "person_name": person_name,
                "person_bio": person_result,
                "event_context": event_context,
                "user_query": user_text
            }
            ctx.storage.set(f"last_person_research_{sender}", person_research_storage)
            ctx.logger.info(f"💾 Stored research results for {person_name}")
            
            person_response = ChatMessage(
                timestamp="",  # type: ignore
                msg_id=uuid4(),
                content=[
                    TextContent(type="text", text=person_result),
                    EndSessionContent(type="end-session"),
                ],
            )
            await ctx.send(sender, person_response)
            return
            
        except Exception as e:
            ctx.logger.exception(f"❌ Person research failed: {e}")
            error_response = ChatMessage(
                timestamp="",  # type: ignore
                msg_id=uuid4(),
                content=[
                    TextContent(
                        type="text",
                        text=f"❌ Person research error: {str(e)}\n\nPlease try again or search for events first."
                    ),
                    EndSessionContent(type="end-session"),
                ],
            )
            await ctx.send(sender, error_response)
            return
    
    # ========================================================================
    # FALLBACK ROUTING - If LLM classification unclear
    # ========================================================================
    elif intent == "unknown":
        # If LLM couldn't classify, try fallback keyword detection
        if is_greeting(user_text):
            intent = "greeting"
        elif is_help_query(user_text):
            intent = "help"
        elif is_event_query(user_text):
            intent = "event"
        else:
            intent = "job"  # Default to job search
        
        ctx.logger.info(f"⚠️ LLM classification unclear, fallback detected: {intent}")
        
        # Re-route based on fallback
        if intent in ["greeting", "help"]:
            welcome_response = ChatMessage(
                timestamp="",  # type: ignore
                msg_id=uuid4(),
                content=[TextContent(type="text", text=WELCOME_MESSAGE)],
            )
            await ctx.send(sender, welcome_response)
            return
    
    # Default: treat as job search query (intent == "job" or fallback)
    ctx.logger.info("💼 Job search query detected, routing to job workflow")
    
    # ========================================================================
    # STEP 5: Parse and Validate Job Search Parameters
    # ========================================================================
    job_request = None
    try:
        params_dict = json.loads(user_text)
        job_request = JobSearchRequest(**params_dict)
        ctx.logger.info("✅ Parsed structured JSON request")
    except (json.JSONDecodeError, Exception):
        # Not JSON - try natural language parsing with Gemini
        ctx.logger.info("💬 Parsing natural language with Gemini...")
        nl_params = parse_natural_language(user_text)
        
        if nl_params:
            try:
                # Clean up None values - replace with defaults
                cleaned_params = {
                    "track": nl_params.get("track") or "intern",
                    "target_role": nl_params.get("target_role") or "Software Engineer",
                    "work_mode": nl_params.get("work_mode") or "none",
                    "locations": nl_params.get("locations") or [],
                    "top_n": nl_params.get("top_n") or 5,
                    "resume_text": nl_params.get("resume_text"),  # Allow None for resume
                }
                
                job_request = JobSearchRequest(**cleaned_params)
                ctx.logger.info("✅ Extracted params from natural language")
            except Exception as e:
                ctx.logger.warning(f"NL params invalid: {e}")
        
        # If parsing failed, ask for clarification
        if not job_request:
            ctx.logger.warning(f"⚠️ Could not parse job query: {user_text[:50]}")
            clarification_response = ChatMessage(
                timestamp="",  # type: ignore
                msg_id=uuid4(),
                content=[
                    TextContent(type="text", text=WELCOME_MESSAGE),  # Show welcome again
                ],
            )
            await ctx.send(sender, clarification_response)
            return
    
    # Validate the parsed parameters
    validation_error = validate_job_params(job_request)
    if validation_error:
        ctx.logger.warning(f"⚠️ Job params incomplete or invalid")
        clarification_response = ChatMessage(
            timestamp="",  # type: ignore
            msg_id=uuid4(),
            content=[
                TextContent(type="text", text=validation_error),
            ],
        )
        await ctx.send(sender, clarification_response)
        return
    
    ctx.logger.info(f"🎯 Target Role: {job_request.target_role}")
    ctx.logger.info(f"📍 Track: {job_request.track}")
    ctx.logger.info(f"🏠 Work Mode: {job_request.work_mode}")
    ctx.logger.info(f"📍 Locations: {job_request.locations}")
    ctx.logger.info(f"🔢 Top N: {job_request.top_n}")
    
    # ========================================================================
    # STEP 6: Create LangGraph Initial State
    # ========================================================================
    try:
        initial_state = create_initial_state(
            track=job_request.track,  # type: ignore
            target_role=job_request.target_role,
            work_mode=job_request.work_mode,
            locations=job_request.locations,
            top_n=job_request.top_n,
            resume_text=job_request.resume_text,
        )
        ctx.logger.info("✅ Created initial LangGraph state")
    except Exception as e:
        ctx.logger.exception(f"❌ Failed to create initial state: {e}")
        error_response = ChatMessage(
            timestamp="",  # type: ignore
            msg_id=uuid4(),
            content=[
                TextContent(type="text", text=f"Error creating search state: {str(e)}"),
                EndSessionContent(type="end-session"),
            ],
        )
        await ctx.send(sender, error_response)
        return
    
    # ========================================================================
    # STEP 7: Run LangGraph Workflow (Existing Phase 6)
    # ========================================================================
    ctx.logger.info("🔄 Starting LangGraph workflow...")
    ctx.logger.info("   (This will fetch jobs, scrape descriptions, score with LLM)")
    
    try:
        final_state = await run_workflow(initial_state)
        ctx.logger.info(f"✅ Workflow completed: status={final_state['status']}")
        ctx.logger.info(f"   Fetched: {final_state['fetched_count']} jobs")
        ctx.logger.info(f"   Scraped: {final_state['scraped_count']} jobs")
        ctx.logger.info(f"   Shortlisted: {final_state['shortlisted_count']} jobs")
        ctx.logger.info(f"   Scored: {final_state['scored_count']} jobs")
        ctx.logger.info(f"   Final results: {len(final_state['ranked_jobs'])} jobs")
    except Exception as e:
        ctx.logger.exception(f"❌ Workflow execution failed: {e}")
        error_response = ChatMessage(
            timestamp="",  # type: ignore
            msg_id=uuid4(),
            content=[
                TextContent(type="text", text=f"Workflow failed: {str(e)}\n\nPlease try again or check the server logs."),
                EndSessionContent(type="end-session"),
            ],
        )
        await ctx.send(sender, error_response)
        return
    
    # Check for workflow errors
    if final_state.get("error"):
        ctx.logger.error(f"❌ Workflow returned error: {final_state['error']}")
        error_response = ChatMessage(
            timestamp="",  # type: ignore
            msg_id=uuid4(),
            content=[
                TextContent(type="text", text=f"Job search error: {final_state['error']}"),
                EndSessionContent(type="end-session"),
            ],
        )
        await ctx.send(sender, error_response)
        return
    
    # ========================================================================
    # STEP 8: Format Results as Natural Language
    # ========================================================================
    response_text = format_job_results(
        final_state=final_state,  # type: ignore
        request=job_request,
    )
    
    # ========================================================================
    # STEP 9: Send Response ChatMessage
    # ========================================================================
    response = ChatMessage(
        timestamp="",  # type: ignore
        msg_id=uuid4(),
        content=[
            TextContent(type="text", text=response_text),
            EndSessionContent(type="end-session"),
        ],
    )
    
    await ctx.send(sender, response)
    ctx.logger.info("✅ Sent job results back to sender")
    ctx.logger.info("=" * 70)


# ============================================================================
# Event Query Handler
# ============================================================================

async def handle_event_query(ctx: Context, sender: str, user_text: str, event_params: Dict[str, Any]):
    """
    Handle event search queries with pre-validated parameters.
    
    Flow:
    1. Use pre-validated event search parameters
    2. Run event workflow (fetch → rank → format)
    3. Send response ChatMessage
    
    Args:
        ctx: Agent context
        sender: Sender address
        user_text: User's event query
        event_params: Pre-validated event parameters from LLM extraction
    """
    ctx.logger.info("🎪 Processing event search...")
    
    query_type = event_params.get("query_type", "location")
    search_term = event_params.get("search_term", "")
    
    ctx.logger.info(f"🔍 Event search: {query_type} = '{search_term}'")
    
    # Run event workflow
    try:
        final_state = await run_event_workflow(
            query_type=query_type,
            search_term=search_term,
            user_query=user_text
        )
        
        formatted_output = final_state.get("formatted_output", "No events found.")
        ctx.logger.info(f"✅ Event search complete: {len(formatted_output)} chars")
        
        # Store event context for person research (if successful)
        ranked_events = final_state.get("ranked_events", [])
        if ranked_events and len(ranked_events) > 0:
            event_storage_data = {
                "timestamp": datetime.now(UTC).isoformat(),
                "events": ranked_events,  # Store all ranked events
                "query_type": query_type,
                "search_term": search_term
            }
            ctx.storage.set(f"event_context_{sender}", event_storage_data)
            ctx.logger.info(f"💾 Stored {len(ranked_events)} event(s) for person research")
        
        # Send response
        response = ChatMessage(
            timestamp="",  # type: ignore
            msg_id=uuid4(),
            content=[
                TextContent(type="text", text=formatted_output),
                EndSessionContent(type="end-session"),
            ],
        )
        
        await ctx.send(sender, response)
        ctx.logger.info("✅ Sent event results back to sender")
        
    except Exception as e:
        ctx.logger.exception(f"❌ Event workflow failed: {e}")
        error_response = ChatMessage(
            timestamp="",  # type: ignore
            msg_id=uuid4(),
            content=[
                TextContent(type="text", text=f"❌ Event search error: {str(e)}\n\nPlease try again later."),
                EndSessionContent(type="end-session"),
            ],
        )
        await ctx.send(sender, error_response)


# ============================================================================
# Response Formatter
# ============================================================================

def format_job_results(final_state: Dict[str, Any], request: JobSearchRequest) -> str:
    """
    Format LangGraph results as natural language for ASI:One.
    
    Args:
        final_state: Final state from LangGraph workflow
        request: Original job search request
        
    Returns:
        Formatted string for ChatMessage
    """
    ranked_jobs = final_state.get("ranked_jobs", [])
    career_insights = final_state.get("career_insights") or {}
    decision_log = final_state.get("decision_log", [])
    
    # Build response text
    lines = []
    
    # Header
   
    lines.append("🎯JobFlow Search Results")
   
    lines.append("")
    
    # Summary
    lines.append(f"🔍 Search: {request.target_role} ({request.track})")
    if request.locations:
        lines.append(f"📍 Locations: {', '.join(request.locations)}")
    if request.work_mode != "none":
        lines.append(f"🏠 Work Mode: {request.work_mode}")
    lines.append("")
    
    # Stats
    lines.append(f"📊 Results Summary:")
    lines.append(f"   • Jobs fetched: {final_state['fetched_count']}")
    lines.append(f"   • Jobs scraped: {final_state['scraped_count']}")
    lines.append(f"   • Jobs shortlisted: {final_state['shortlisted_count']}")
    lines.append(f"   • Jobs scored: {final_state['scored_count']}")
    lines.append(f"   • Final matches: {len(ranked_jobs)}")
    lines.append("")
    
    # Top Jobs
    if ranked_jobs:
        lines.append("📋 Top Matching Jobs:")
        lines.append("-" * 40)
        
        for i, job in enumerate(ranked_jobs, 1):
            lines.append("")
            lines.append(f"{i}. {job.get('company', 'Unknown')} - {job.get('title', 'Unknown')}")
            lines.append(f"   ⭐ Score: {job.get('score', 'N/A')}/100")
            
            locations = job.get('locations', [])
            if locations:
                lines.append(f"   📍 Location: {', '.join(locations)}")
            
            reasons = job.get('reasons', [])
            if reasons:
                lines.append(f"   ✅ Why: {reasons[0]}")
            
            tips = job.get('tips', [])
            if tips:
                lines.append(f"   💡 Tip: {tips[0]}")
            
            ats_keywords = job.get('ats_keywords', [])
            if ats_keywords:
                lines.append(f"   🔑 Keywords: {', '.join(ats_keywords[:5])}")
            
            apply_url = job.get('apply_url', '')
            if apply_url:
                lines.append(f"   🔗 Apply: {apply_url}")
        
        lines.append("")
    else:
        lines.append("❌ No matching jobs found.")
        lines.append("")
        lines.append("💡 Try these suggestions:")
        lines.append("   • Broaden your role (e.g., 'Software Engineer')")
        lines.append("   • Remove location filters")
        lines.append("   • Set work_mode to 'none'")
        lines.append("")
    
    # Career Insights (from Advisor Agent)
    if career_insights:
        skill_gaps = career_insights.get("skill_gaps", [])
        resume_tips = career_insights.get("resume_tips", [])
        application_strategy = career_insights.get("application_strategy", "")
        learning_recs = career_insights.get("learning_recommendations", [])
        
        if skill_gaps or resume_tips or application_strategy:
            lines.append("-" * 40)
            lines.append("💡 Career Insights (from AI Advisor):")
            lines.append("")
            
            if skill_gaps:
                lines.append("   🎯 Skills to develop:")
                for skill in skill_gaps[:5]:
                    lines.append(f"      • {skill}")
                lines.append("")
            
            if resume_tips:
                lines.append("   📝 Resume tips:")
                for tip in resume_tips:
                    lines.append(f"      • {tip}")
                lines.append("")
            
            if application_strategy:
                lines.append(f"   🎯 Strategy: {application_strategy}")
                lines.append("")
            
            if learning_recs:
                lines.append("   📚 Learning recommendations:")
                for rec in learning_recs:
                    lines.append(f"      • {rec}")
                lines.append("")
    
    # Agent Decisions (for transparency)
    if decision_log:
        lines.append("-" * 40)
        lines.append(f"🤖 Agent Decisions: {len(decision_log)} autonomous decisions")
        
        # Show first few decisions with reasoning
        for i, decision in enumerate(decision_log[:3], 1):
            agent = decision.get('agent', 'unknown')
            decision_made = decision.get('decision', decision.get('action', 'N/A'))
            reasoning = decision.get('reasoning', '')
            confidence = decision.get('confidence', 0)
            
            lines.append(f"   {i}. {agent.upper()}: {decision_made}")
            if reasoning:
                lines.append(f"      Reason: {reasoning[:80]}...")
            if confidence:
                lines.append(f"      Confidence: {confidence:.0%}")
        
        if len(decision_log) > 3:
            lines.append(f"   ... and {len(decision_log) - 3} more decisions")
        
        lines.append("")
    
  
    lines.append("Powered by JobFlow AI 🚀")
    
    
    return "\n".join(lines)


# ============================================================================
# Shutdown Event
# ============================================================================

@job_orchestrator.on_event("shutdown")
async def shutdown(ctx: Context):
    """Log shutdown."""
    ctx.logger.info("👋 JobFlow Orchestrator shutting down")


# ============================================================================
# Include Protocol (CRITICAL for ASI:One to discover this agent)
# ============================================================================

job_orchestrator.include(chat_proto, publish_manifest=True)


# ============================================================================
# Entry Point
# ============================================================================

# Entry point
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("🚀 JobFlow Orchestrator - Local Agent Inspector Mode")
    print("=" * 70)
    print(f"Agent Address: {job_orchestrator.address}")
    print(f"Port: {ORCHESTRATOR_PORT}")
    print("=" * 70)
    
    # Fund agent if low (like coworker's example)
    try:
        fund_agent_if_low(job_orchestrator.wallet.address())  # type: ignore
        print("✅ Agent funding checked")
    except Exception as e:
        print(f"⚠️  Could not fund agent: {e}")
    
    print("\nStarting agent... Look for 'Agent inspector available at' URL in logs!\n")
    
    job_orchestrator.run()

