"""
LLM prompts for person research feature
"""

PERSON_EXTRACTION_PROMPT = """Extract person name(s) from the user's query about event hosts.

User Query: {query}

Event Context:
- Event: {event_name}
- Hosts: {people_hosts}
- Company: {company}

Determine if the user wants info about:
1. ALL hosts from the event
2. A SPECIFIC person mentioned by name

Return JSON ONLY:
{{"target": "all", "names": ["name1", "name2", ...]}}

OR

{{"target": "specific", "names": ["specific_name"]}}

Examples:
- "Tell me about the hosts" → {{"target": "all", "names": ["Sana Wajid", "Kevin Brown", ...]}}
- "Who is Sana Wajid?" → {{"target": "specific", "names": ["Sana Wajid"]}}
- "Info about Kevin Brown" → {{"target": "specific", "names": ["Kevin Brown"]}}

CRITICAL: Return ONLY valid JSON, no other text.
"""

CREDIBILITY_CHECK_PROMPT = """Validate if these search results are about the correct person in the tech/AI industry.

Person: {name}
Company Context: {company}
Event: {event_name}

Search Results Summary:
{search_results}

Analysis Task:
1. Is this person in the tech/AI/startup industry?
2. Does the company/role match the event context ({company})?
3. Are these credible sources (LinkedIn, company website, news, tech blogs)?
4. Is this the RIGHT person (not a different {name} in sports, entertainment, etc.)?

Return JSON ONLY:
{{
  "is_credible": true/false,
  "reason": "brief explanation if not credible",
  "bio": "4-5 sentence professional bio ONLY if credible, otherwise empty string"
}}

Bio should include:
- Current role and company
- Background/expertise
- Notable achievements
- Relevance to tech/AI

If NOT credible, explain why:
- "Search results show {name} as a baseball player, not tech professional"
- "No verifiable information found for {name} at {company}"
- "Results are about a different {name} in unrelated industry"

CRITICAL: Return ONLY valid JSON, no other text.
"""

