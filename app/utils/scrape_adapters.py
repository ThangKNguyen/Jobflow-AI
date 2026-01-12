# app/utils/scrape_adapters.py
from __future__ import annotations

from typing import Protocol, Optional, Dict
from urllib.parse import urlparse
from bs4 import BeautifulSoup


# ---------- small helpers ----------

def og_content(soup: BeautifulSoup, prop: str) -> Optional[str]:
    """
    Return the value of <meta property="prop" content="..."> as a string, or None.
    Handles cases where BeautifulSoup returns a list-like value.
    """
    el = soup.select_one(f'meta[property="{prop}"]')
    if not el or not el.has_attr("content"):
        return None

    val = el.get("content")  # could be str | list | other
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        # join only stringy parts
        val = " ".join(v for v in val if isinstance(v, str))
    else:
        val = str(val)

    val = val.strip()
    return val if val else None

def domain(url: str) -> str:
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""

def biggest_block_text(soup: BeautifulSoup) -> str:
    """Find the div/section with the most text and return a cleaned string."""
    best = ""
    for node in soup.find_all(["div", "section"]):
        txt = node.get_text(separator="\n", strip=True)
        if len(txt) > len(best):
            best = txt
    # normalize whitespace
    lines = [ln.strip() for ln in best.splitlines() if ln.strip()]
    return "\n".join(lines)

def first_text(soup: BeautifulSoup, css: str) -> str:
    el = soup.select_one(css)
    return el.get_text(strip=True) if el else ""

def safe_title(soup: BeautifulSoup) -> str:
    """Prefer <h1>, fall back to <title>."""
    t = soup.find("h1")
    if t:
        return t.get_text(strip=True)
    t = soup.find("title")
    return t.get_text(strip=True) if t else ""


# ---------- adapter protocol ----------

class Adapter(Protocol):
    def match(self, url: str) -> bool: ...
    def extract(self, html: str) -> Dict[str, str]: ...
    # keys: title, company, location, text (all strings; empty if unknown)


# ---------- concrete adapters ----------

class GenericAdapter:
    """Fallback adapter for unknown sites."""
    def match(self, url: str) -> bool:
        return True  # last in registry

    def extract(self, html: str) -> Dict[str, str]:
        soup = BeautifulSoup(html, "lxml")
        title = safe_title(soup)
        company = (
            og_content(soup, "og:site_name")
            or first_text(soup, '[data-company], [itemprop="hiringOrganization"]')
            or ""
        )
        location = (
            first_text(soup, '[data-location], [itemprop="jobLocation"]')
            or ""
        )
        text = biggest_block_text(soup)
        return {"title": title, "company": company, "location": location, "text": text}


class GreenhouseAdapter:
    def match(self, url: str) -> bool:
        d = domain(url)
        return "greenhouse.io" in d or "boards.greenhouse.io" in d or "job-boards.greenhouse.io" in d

    def extract(self, html: str) -> Dict[str, str]:
        soup = BeautifulSoup(html, "lxml")
        title = first_text(soup, "h1.app-title, h1, .opening .title")
        company = og_content(soup, "og:site_name") or first_text(soup, ".company-name, .company")
        location = first_text(soup, ".location, .app-location, .opening .location")
        text = biggest_block_text(soup)
        return {"title": title, "company": company, "location": location, "text": text}


class LeverAdapter:
    def match(self, url: str) -> bool:
        return "jobs.lever.co" in domain(url)

    def extract(self, html: str) -> Dict[str, str]:
        soup = BeautifulSoup(html, "lxml")
        title = first_text(soup, ".posting-headline h2, h2.posting-title, h1")
        company = og_content(soup, "og:site_name") or first_text(soup, ".company")
        location = first_text(soup, ".location, .posting-categories .location")
        text = biggest_block_text(soup)
        return {"title": title, "company": company, "location": location, "text": text}


class AshbyAdapter:
    def match(self, url: str) -> bool:
        d = domain(url)
        return "ashbyhq.com" in d or "jobs.ashbyhq.com" in d
    
    def extract(self, html: str) -> Dict[str, str]:
        soup = BeautifulSoup(html, "lxml")
        
        # Try multiple selectors
        title = (
            first_text(soup, "h1") or
            first_text(soup, ".job-title") or
            first_text(soup, '[data-testid="JobTitle"]')
        )
        
        company = (
            og_content(soup, "og:site_name") or
            first_text(soup, ".company") or
            first_text(soup, '[data-company]') or
            first_text(soup, '[data-testid="Company"]')
        )
        
        location = (
            first_text(soup, '[data-testid="JobLocation"]') or
            first_text(soup, ".location") or
            first_text(soup, '[data-location]')
        )
        
        text = biggest_block_text(soup)
        return {"title": title, "company": company, "location": location, "text": text}


class BambooHRAdapter:
    def match(self, url: str) -> bool:
        return "bamboohr.com" in domain(url)
    
    def extract(self, html: str) -> Dict[str, str]:
        soup = BeautifulSoup(html, "lxml")
        
        title = (
            first_text(soup, "h1") or
            first_text(soup, ".job-title") or
            first_text(soup, '[class*="JobTitle"]')
        )
        
        company = (
            og_content(soup, "og:site_name") or
            first_text(soup, ".company-name") or
            first_text(soup, '[class*="Company"]')
        )
        
        location = (
            first_text(soup, ".location") or
            first_text(soup, '[data-location]') or
            first_text(soup, '[class*="Location"]')
        )
        
        text = biggest_block_text(soup)
        return {"title": title, "company": company, "location": location, "text": text}


class WorkdayAdapter:
    """Workday often embeds description in ld+json - enhanced version."""
    
    def match(self, url: str) -> bool:
        d = domain(url)
        return "workdayjobs.com" in d or "myworkdayjobs.com" in d or "wd" in d
    
    def _ldjson_desc(self, soup: BeautifulSoup) -> str:
        """Extract description from all ld+json blocks and merge."""
        import json
        
        all_descriptions = []
        
        for sc in soup.find_all("script", {"type": "application/ld+json"}):
            try:
                text_content = sc.get_text(strip=True)
                if not text_content:
                    continue
                
                data = json.loads(text_content)
            except (json.JSONDecodeError, Exception):
                continue
            
            # Handle both single dict and list of dicts
            blocks = [data] if isinstance(data, dict) else [d for d in data if isinstance(d, dict)]
            
            for b in blocks:
                # Try multiple keys where description might be
                desc = b.get("description") or b.get("jobDescription") or b.get("qualifications")
                
                if desc:
                    # Parse HTML in description
                    desc_soup = BeautifulSoup(str(desc), "lxml")
                    text = desc_soup.get_text(separator="\n", strip=True)
                    
                    if text and len(text) > 50:  # Only add meaningful content
                        all_descriptions.append(text)
        
        # Merge all descriptions, removing duplicates
        if all_descriptions:
            # Remove duplicate blocks
            unique_descriptions = []
            seen = set()
            for desc in all_descriptions:
                # Use first 100 chars as fingerprint
                fingerprint = desc[:100]
                if fingerprint not in seen:
                    seen.add(fingerprint)
                    unique_descriptions.append(desc)
            
            # Join with double newline
            merged = "\n\n".join(unique_descriptions)
            
            # Clean up whitespace
            lines = [ln.strip() for ln in merged.splitlines() if ln.strip()]
            return "\n".join(lines)
        
        return ""
    
    def _fallback_extraction(self, soup: BeautifulSoup) -> str:
        """Fallback: look for common Workday content divs."""
        # Try common Workday selectors
        selectors = [
            '[data-automation-id="jobPostingDescription"]',
            '.css-1t92ljv',  # Common Workday class
            'div[id*="jobDescriptionText"]',
            'div[class*="Job"]',
            'div[class*="description"]',
        ]
        
        for selector in selectors:
            elem = soup.select_one(selector)
            if elem:
                text = elem.get_text(separator="\n", strip=True)
                if len(text) > 200:  # Meaningful content
                    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                    return "\n".join(lines)
        
        return ""
    
    def extract(self, html: str) -> Dict[str, str]:
        soup = BeautifulSoup(html, "lxml")
        
        title = safe_title(soup)
        company = og_content(soup, "og:site_name") or ""
        location = first_text(soup, '[data-automation-id="locations"], [data-automation-id="jobPostingLocation"], .location')
        
        # Try ld+json first (preferred)
        text = self._ldjson_desc(soup)
        
        # If ld+json failed, try fallback selectors
        if not text or len(text) < 200:
            fallback = self._fallback_extraction(soup)
            if fallback and len(fallback) > len(text):
                text = fallback
        
        # Last resort: biggest block
        if not text or len(text) < 200:
            text = biggest_block_text(soup)
        
        return {"title": title, "company": company, "location": location, "text": text}


# ---------- registry + dispatcher ----------

_REGISTRY: list[Adapter] = [
    GreenhouseAdapter(),
    LeverAdapter(),
    AshbyAdapter(),
    BambooHRAdapter(),
    WorkdayAdapter(),
    GenericAdapter(),   # keep last
]

def choose_adapter(url: str) -> Adapter:
    for a in _REGISTRY:
        if a.match(url):
            return a
    return GenericAdapter()
