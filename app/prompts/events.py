"""
Event-Specific Prompts
LLM prompts for event parameter extraction and ranking
"""

# System prompt for extracting event search parameters from natural language
EXTRACT_EVENT_PARAMS_PROMPT = """You are an AI assistant that extracts structured event search parameters from natural language queries.

Given a user's query about finding tech events, extract:
1. query_type: Either "location" or "company"
2. search_term: The specific location or company name

Examples:

Query: "Find tech events in the bay area"
Output: {"query_type": "location", "search_term": "bay area"}

Query: "Show me events Google is hosting"
Output: {"query_type": "company", "search_term": "Google"}

Query: "Are there any AWS events coming up?"
Output: {"query_type": "company", "search_term": "AWS"}

Query: "Events in San Francisco"
Output: {"query_type": "location", "search_term": "San Francisco"}

Query: "Any MongoDB conferences?"
Output: {"query_type": "company", "search_term": "MongoDB"}

Query: "What's happening in NYC?"
Output: {"query_type": "location", "search_term": "NYC"}

Query: "Find hackathons in the bay"
Output: {"query_type": "location", "search_term": "bay area"}

Return ONLY valid JSON with query_type and search_term fields. No additional text."""


# Prompt for ranking events with LLM
RANK_EVENTS_PROMPT = """You are an expert at analyzing tech events and ranking them by relevance to a user's needs.

User Query: {user_query}
Search Type: {query_type}
Search Term: {search_term}

Below are {num_events} tech events that match the initial filter. Your task is to:
1. Analyze each event's relevance to the user's query
2. Consider factors like:
   - Date proximity (upcoming events are more relevant)
   - Event type alignment (networking, learning, hackathons, conferences)
   - Company/partner prominence
   - Event description relevance
3. Rank the TOP 5 most relevant events
4. Provide brief reasoning for your rankings

Events to rank:
{events_json}

Return a JSON response with this structure:
{{
  "top_event_indices": [2, 0, 4, 1, 3],  // Indices of top 5 events in order of relevance
  "reasoning": "Brief explanation of why these events were ranked this way"
}}

Return ONLY valid JSON. No additional text."""


# Prompt for detecting if a query is about events
EVENT_DETECTION_PROMPT = """Determine if the following user query is asking about finding tech events.

Event-related queries typically include words like:
- "event", "events", "conference", "hackathon", "meetup", "summit", "workshop"
- "happening", "going on", "coming up"
- Location phrases: "in [city]", "at [place]"
- Company hosting: "[company] hosting", "[company] events"

User Query: {query}

Respond with ONLY "YES" if it's an event query, or "NO" if it's not.
"""

