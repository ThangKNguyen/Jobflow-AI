"""
Event Data Processing Script

Processes events from Cerebral Valley CSVs:
1. Loads CSV data
2. Scrapes event pages for details
3. Uses Gemini API to format into structured JSON
4. Saves as events/events.json
"""

import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables
load_dotenv()

# Configuration
PROJECT_ROOT = Path(__file__).parent.parent
CSV_FILES = [
    PROJECT_ROOT / "Generative AI Events [by cerebralvalley.ai] - 2025 Events.csv",
    PROJECT_ROOT / "Generative AI Events [by cerebralvalley.ai] - 2025 Hackathons.csv"
]
OUTPUT_FILE = PROJECT_ROOT / "events" / "events.json"
EXAMPLES_FILE = PROJECT_ROOT / "events" / "examples.json"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Configure Gemini
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

# Sample size for testing
SAMPLE_SIZE = None  # Process ALL events (set to None for all)


def load_csv_events(csv_path: Path) -> List[Dict]:
    """Load events from CSV file, tracking year context from separator rows."""
    events = []
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
        # Find the header row (contains "Month,Event,Date,Time (PST),Location,Link")
        header_idx = None
        for idx, line in enumerate(lines):
            if 'Month,Event,Date' in line:
                header_idx = idx
                break
        
        if header_idx is None:
            print(f"  ⚠️  No header row found in {csv_path.name}")
            return events
        
        # Parse CSV starting from header row
        csv_content = ''.join(lines[header_idx:])
        reader = csv.DictReader(csv_content.splitlines())
        
        # Track current year context
        # Events ABOVE a year separator belong to that year
        # Events BELOW a year separator belong to the previous year
        # Start with 2026 (most recent year in CSV)
        current_year = 2026
        
        for row in reader:
            month = row.get('Month', '').strip()
            
            # Check if this row is a year separator (e.g., "2026,,,,")
            if month.isdigit() and len(month) == 4:
                separator_year = int(month)
                # Events AFTER this separator are from the year BEFORE the separator
                current_year = separator_year - 1
                continue  # Skip the separator row itself
            
            # Skip empty rows or rows without links
            link = row.get('Link', '').strip()
            event_name = row.get('Event', '').strip()
            
            if not link or not event_name or not link.startswith('http'):
                continue
            
            # Parse date and append year
            date_str = row.get('Date', '').strip()
            if date_str:
                # Append year to date (e.g., "January 5" -> "January 5, 2026")
                if ',' not in date_str or str(current_year) not in date_str:
                    # Only append year if not already present
                    date_str = f"{date_str}, {current_year}"
            
            events.append({
                'event_title': event_name,
                'date': date_str,
                'time': row.get('Time (PST)', '').strip(),
                'location': row.get('Location', '').strip(),
                'link': link,
                'month': month,
                'year': current_year  # Store year for reference
            })
    
    return events


def parse_event_date(date_str: str) -> Optional[datetime]:
    """
    Parse event date string into datetime object.
    Handles various date formats from the CSV.
    
    Args:
        date_str: Date string from CSV
        
    Returns:
        datetime object or None if parsing fails
    """
    if not date_str or date_str.strip() == "":
        return None
    
    date_str = date_str.strip()
    
    # Handle date ranges (e.g., "January 14-16, 2026" -> use start date "January 14, 2026")
    if '-' in date_str and ',' in date_str:
        # Extract the start date from range
        parts = date_str.split('-')
        if len(parts) >= 2:
            # "January 14-16, 2026" -> "January 14, 2026"
            month_day = parts[0].strip()
            year_part = date_str.split(',')[-1].strip()
            date_str = f"{month_day}, {year_part}"
    
    # Common date formats in the CSV
    date_formats = [
        "%B %d, %Y",          # January 5, 2026 (most common after our processing)
        "%b %d, %Y",          # Jan 5, 2026
        "%Y-%m-%d",           # 2025-12-13
        "%m/%d/%Y",           # 12/13/2025
        "%Y/%m/%d",           # 2025/12/13
        "%m-%d-%Y",           # 12-13-2025
        "%d/%m/%Y",           # 13/12/2025
    ]
    
    for fmt in date_formats:
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue
    
    # If no format matches, return None
    return None


def scrape_event_page(url: str) -> Optional[str]:
    """
    Scrape event page and extract raw HTML/text.
    Returns raw content for ASI:One to parse.
    """
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        # Get text content
        text = soup.get_text(separator='\n', strip=True)
        
        # Limit to first 3000 chars to avoid token limits
        return text[:3000]
        
    except Exception as e:
        print(f"  ⚠️  Scraping failed for {url}: {e}")
        return None


def format_with_gemini(scraped_content: str, csv_data: Dict) -> Optional[Dict]:
    """
    Use Gemini API to extract structured event data with JSON mode.
    """
    if not GEMINI_API_KEY:
        print("❌ GEMINI_API_KEY not found in environment!")
        return None
    
    # Truncate if too long (prevent token limit errors)
    max_content_length = 3000
    if len(scraped_content) > max_content_length:
        scraped_content = scraped_content[:max_content_length]
    
    # Create prompt
    prompt = f"""Extract structured event data from the web content and CSV data below.

CSV Data:
- Event Title: {csv_data['event_title']}
- Date: {csv_data['date']}
- Time: {csv_data['time']}
- Location: {csv_data['location']}
- Link: {csv_data['link']}

Scraped Content:
{scraped_content}

Return a JSON object with these exact fields:
- event_name: string (use CSV title as baseline)
- company: string (main organizer/host company)
- partner_companies: array of strings (partner/sponsor companies)
- date: string (use CSV date)
- time: string (use CSV time)
- location: string (use CSV location)
- company_hosts: array of strings (company co-hosts if any)
- people_hosts: array of strings (individual host names like "John Doe from Company")
- registration: string (e.g., "Open", "Closed", "Approval Required")
- ticket_price: string (e.g., "Free", "$50", "Free (RSVP Required)")
- description: string (brief event description, 1-2 sentences)
- link: string (use CSV link: {csv_data['link']})

Rules:
- Extract company names, people hosts, and description from scraped content
- If information is missing, use empty string "" or empty array []
- Ensure all 12 fields are present
- For people_hosts, include their company if mentioned (e.g., "Jane Smith from TechCorp")
"""
    
    try:
        # Use Gemini 2.5 Flash with JSON mode for structured output
        model = genai.GenerativeModel(
            'gemini-2.5-flash',
            generation_config={
                "temperature": 0.1,
                "max_output_tokens": 3000,  # Increased to ensure complete JSON
                "response_mime_type": "application/json",  # Force JSON output
            }
        )
        
        response = model.generate_content(prompt)
        
        # With JSON mode, response should be valid JSON
        content = response.text.strip()
        
        # Parse JSON
        parsed_event = json.loads(content)
        
        # Validate all required fields are present
        required_fields = [
            "event_name", "company", "partner_companies", "date", "time",
            "location", "company_hosts", "people_hosts", "registration",
            "ticket_price", "description", "link"
        ]
        
        for field in required_fields:
            if field not in parsed_event:
                parsed_event[field] = [] if field.endswith('s') and field not in ['registration', 'ticket_price', 'description'] else ""
        
        return parsed_event
        
    except json.JSONDecodeError as e:
        print(f"  ❌ JSON parsing error: {e}")
        if 'content' in locals():
            print(f"     Content preview: {content[:200]}")
        return None
    except Exception as e:
        print(f"  ❌ Gemini API error: {e}")
        return None


def process_events(sample_size: Optional[int] = SAMPLE_SIZE):
    """Main processing function."""
    print("=" * 70)
    print("🎯 Event Data Processing Script")
    print("=" * 70)
    
    # Load existing events to avoid reprocessing
    existing_events = []
    existing_links = set()
    if OUTPUT_FILE.exists():
        try:
            with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
                existing_events = existing_data.get('events', [])
                existing_links = {e['link'] for e in existing_events}
            print(f"📋 Found {len(existing_events)} existing events")
        except Exception as e:
            print(f"⚠️  Could not load existing events: {e}")
    
    # Load all events from CSVs
    all_events = []
    for csv_file in CSV_FILES:
        if csv_file.exists():
            print(f"📂 Loading: {csv_file.name}")
            events = load_csv_events(csv_file)
            all_events.extend(events)
            print(f"   ✅ Loaded {len(events)} events")
    
    print(f"\n📊 Total events loaded: {len(all_events)}")
    
    # Filter out past events (only keep future events)
    today = datetime.now()
    future_events = []
    past_events_count = 0
    unparseable_dates_count = 0
    
    for event in all_events:
        event_date = parse_event_date(event['date'])
        if event_date is None:
            # If we can't parse the date, include it (don't filter out)
            future_events.append(event)
            unparseable_dates_count += 1
        elif event_date.date() >= today.date():
            future_events.append(event)
        else:
            past_events_count += 1
    
    print(f"📅 Filtered out {past_events_count} past events (before {today.strftime('%B %d, %Y')})")
    if unparseable_dates_count > 0:
        print(f"⚠️  {unparseable_dates_count} events with unparseable dates (kept for processing)")
    print(f"🔮 Future events: {len(future_events)}")
    
    # Filter out already processed events
    unprocessed_events = [e for e in future_events if e['link'] not in existing_links]
    print(f"🔄 Unprocessed future events: {len(unprocessed_events)}")
    
    # Determine sample size
    if sample_size is None:
        sample = unprocessed_events
        print(f"🎯 Processing ALL {len(sample)} unprocessed events\n")
    else:
        sample = unprocessed_events[:sample_size]
        print(f"🎯 Processing first {sample_size} unprocessed events\n")
    
    # Process sample
    processed_events = []
    
    for idx, event in enumerate(sample, 1):
        print(f"[{idx}/{len(sample)}] Processing: {event['event_title'][:50]}...")
        
        # Step 1: Scrape event page
        scraped_content = scrape_event_page(event['link'])
        
        if not scraped_content:
            print(f"  ⚠️  Skipping (scraping failed)")
            continue
        
        # Step 2: Format with Gemini
        formatted_event = format_with_gemini(scraped_content, event)
        
        if formatted_event:
            processed_events.append(formatted_event)
            print(f"  ✅ Successfully processed")
        else:
            print(f"  ⚠️  Skipping (formatting failed)")
        
        # Rate limiting - be respectful to Gemini API
        if idx < len(sample):
            time.sleep(1)  # 1 second between requests
    
    # Save results (merge with existing)
    all_processed_events = existing_events + processed_events
    print(f"\n💾 Saving {len(all_processed_events)} total events ({len(existing_events)} existing + {len(processed_events)} new)")
    
    output_data = {"events": all_processed_events}
    
    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Processing complete!")
    print(f"📁 Output saved to: {OUTPUT_FILE}")
    print(f"📊 Successfully processed: {len(processed_events)}/{len(sample)} new events")
    print(f"📈 Total events in file: {len(all_processed_events)}")


if __name__ == "__main__":
    # Check for API key
    if not GEMINI_API_KEY:
        print("❌ Error: GEMINI_API_KEY not found in .env file!")
        print("Please add: GEMINI_API_KEY=your_key_here")
        exit(1)
    
    try:
        process_events()
    except KeyboardInterrupt:
        print("\n\n⚠️  Processing interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise

