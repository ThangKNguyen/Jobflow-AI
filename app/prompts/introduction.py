"""
LLM prompts for introduction message generation
"""

MESSAGE_GENERATION_PROMPT = """Generate a personalized professional introduction message to help someone connect with a tech industry professional.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PERSON TO CONTACT:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Name: {person_name}
Background: {person_bio}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
YOUR BACKGROUND:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{user_info}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EVENT CONTEXT:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Event: {event_name}
Company: {company}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MESSAGE FORMAT: {format_type}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

FORMAT GUIDELINES:

📧 **EMAIL FORMAT:**
- Subject line (clear and engaging)
- Professional greeting
- 2 SHORT paragraphs (150-200 words total):
  * Paragraph 1: Introduction + why you're reaching out (reference the event)
  * Paragraph 2: Brief background + relevant skills + call-to-action
- Professional closing with signature
- KEEP IT CONCISE - shorter is better

💼 **LINKEDIN FORMAT:**
- Short connection message (300 characters maximum)
- Friendly but professional tone
- Reference specific detail from their profile
- Clear reason for connecting
- No formal greeting/closing needed

📝 **GENERAL FORMAT:**
- Versatile message that works for email, LinkedIn, or in-person
- 1-2 SHORT paragraphs (100-150 words total)
- Balance between professional and approachable
- Can be adapted to different platforms
- KEEP IT BRIEF AND PUNCHY

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CRITICAL REQUIREMENTS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. **Be Authentic & Personalized**
   - Reference SPECIFIC details from their background (not generic praise)
   - Find genuine connections between your experience and theirs
   - Show you've done your research

2. **Event Connection**
   - Mention the specific event/company
   - Explain how you learned about them through this event

3. **Value Alignment**
   - Highlight skills/experience that align with their work
   - Show mutual benefit of connecting
   - Be specific about shared interests

4. **Clear Purpose**
   - State why you're reaching out
   - Include actionable next step (meeting, call, coffee chat)
   - Make it easy for them to respond

5. **Professional Tone**
   - Warm but respectful
   - Not overly casual or overly formal
   - Show enthusiasm without being pushy

6. **NO Generic Templates**
   - Every message must be unique to this specific connection
   - Avoid phrases like "I came across your profile" without context
   - Make it feel human, not AI-generated

7. **KEEP IT SHORT & CONCISE** ⚠️
   - Email: Max 200 words, 2 paragraphs
   - General: Max 150 words, 1-2 paragraphs
   - LinkedIn: Max 300 characters
   - Shorter messages get better response rates
   - Every word must add value - no fluff

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GENERATE THE {format_type} INTRODUCTION MESSAGE:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

⚠️ REMEMBER: KEEP IT CONCISE! Quality over quantity. Be brief and impactful.
"""

ASK_USER_INFO_MESSAGE = """📝 **Great! I'll help you craft a personalized introduction message.**

Please share information about yourself so I can tailor the message:

🎓 **Your Background:**
• Name and current role/school
• Year/graduation date (if student)

💼 **Your Skills & Experience:**
• Technical skills (languages, frameworks, tools)
• Relevant projects or work experience
• Areas of expertise or interest

🎯 **Connection Purpose:**
• Why you want to connect with this person
• What you hope to discuss or learn
• How you think you could collaborate or add value

📋 **You can:**
• Paste your resume for comprehensive details
• Write a brief summary (2-3 paragraphs)
• List bullet points of key information

The more specific you are, the better I can personalize your message! 🚀"""

ASK_FORMAT_SELECTION_MESSAGE = """📧 **Which message format would you like?**

Choose the format that best fits how you plan to reach out:

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

**A) 📧 EMAIL FORMAT**
• Professional email with subject line
• 2 short paragraphs (~200 words)
• Formal but warm tone
• Best for: Cold outreach, formal introduction requests

**B) 💼 LINKEDIN FORMAT**
• Short connection message (300 characters max)
• Casual but professional
• Direct and friendly
• Best for: LinkedIn connection requests, quick intros

**C) 📝 GENERAL FORMAT**
• Versatile message (150 words)
• Works for any platform
• Adaptable tone
• Best for: In-person follow-ups, flexible outreach

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

**Reply with: A, B, or C**

Example: "A" or "I'd like format B" or "LinkedIn format please"
"""

