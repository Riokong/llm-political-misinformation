#!/usr/bin/env python3


import argparse
import json
import re
import time
from dataclasses import dataclass, asdict
from typing import List, Optional, Set
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

BASE = "https://www.politifact.com"
# List page filtered by rating slug + year + page number:
# Known slugs: true, mostly-true, half-true, mostly-false, false, pants-fire, no-flip, half-flip, full-flop
LIST_TMPL = BASE + "/factchecks/list/?ruling={slug}&pubdate={year}&page={page}"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}

# Map human-facing rating names → list-page slug
RATING_TO_SLUG = {
    "true": "true",
    "mostly true": "mostly-true",
    "half true": "half-true",
    "mostly false": "mostly-false",
    "false": "false",
    "pants on fire": "pants-fire",
    "no flip": "no-flip",
    "half flip": "half-flip",
    "full flop": "full-flop",
}

@dataclass
class FactItem:
    year: int
    title: str
    claim_text: str
    speaker: Optional[str]
    statement_date: Optional[str]
    rating: str
    article_date: Optional[str]
    url: str

def soup_get(url: str, delay: float) -> BeautifulSoup:
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    time.sleep(delay)  # polite pause after each request
    return BeautifulSoup(resp.text, "html.parser")

def extract_list_urls_for(year: int, rating_slugs: List[str], delay: float) -> List[str]:
    """
    Collect fact-check URLs for a given year by visiting the list pages for each rating slug.
    """
    urls: List[str] = []
    seen = set()

    # If no slugs (because user supplied ratings that we don't map), still crawl nothing here.
    for slug in rating_slugs:
        page = 1
        while True:
            list_url = LIST_TMPL.format(slug=slug, year=year, page=page)
            soup = soup_get(list_url, delay)

            # Find all links to /factchecks/...
            page_urls = []
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if href.startswith("/factchecks/"):
                    full = BASE + href
                    if full not in seen:
                        seen.add(full)
                        page_urls.append(full)

            if not page_urls:
                break

            urls.extend(page_urls)
            page += 1

    return urls

def txt(el) -> str:
    return re.sub(r"\s+", " ", el.get_text(strip=True)) if el else ""

def parse_rating_from_page_text(text: str) -> Optional[str]:
    # Look for "We rate ... <Rating>."
    m = re.search(
        r"We rate .*?\s(True|Mostly True|Half True|Mostly False|False|Pants on Fire|Full Flop|Half Flip|No Flip)\.?",
        text, re.I
    )
    if m:
        return m.group(1).title()
    return None

def speaker_slug_from_url(url: str) -> Optional[str]:

    try:
        parts = urlparse(url).path.strip("/").split("/")
        if len(parts) >= 5 and parts[0] == "factchecks":
            return parts[4]
    except Exception:
        pass
    return None

def humanize_slug(slug: str) -> str:
    # Nice casing for slugs like "donald-trump", "x-posts", "facebook-posts"
    if not slug:
        return ""
    parts = slug.split("-")
    out = []
    for p in parts:
        if p in {"ii", "iii", "iv"}:
            out.append(p.upper())
        elif p == "jr" or p == "jr.":
            out.append("Jr.")
        elif p == "x":
            out.append("X")
        else:
            out.append(p.capitalize())
    # Keep "posts" lower-case to match PolitiFact cards (“X posts”, “Facebook posts”).
    if out and out[-1].lower() == "posts":
        out[-1] = "posts"
    return " ".join(out)

def extract_speaker(soup: BeautifulSoup, url: str) -> Optional[str]:
  
    # 1) Try DOM near "stated on ..."
    stated = soup.find(string=re.compile(r"\bstated on\b", re.I))
    if stated:
        block = stated.parent
        if block:
            # Check a few previous nodes for a person link in the article header area.
            for a in block.find_all_previous("a", href=True, limit=6):
                href = a.get("href", "")
                if re.match(r"^/(?:person|people|personalities)/", href, re.I):
                    cand = txt(a)
                    if cand:
                        return cand
            # Sometimes the speaker is plain text without a link ("X posts", "Facebook posts")
            prev_text_node = block.find_previous(string=True)
            if prev_text_node:
                cand = prev_text_node.strip()
                if 2 <= len(cand) <= 80:
                    return cand

    # 2) Fallback: from URL segment
    slug = speaker_slug_from_url(url)
    if slug:
        return humanize_slug(slug)
    return None

def extract_claim_text(soup: BeautifulSoup, title: str) -> str:
    """
    Prefer the first substantive text immediately after the "stated on ...:" line.
    Fallback to the article title if not found.
    """
    stated = soup.find(string=re.compile(r"stated on .*?:", re.I))
    if stated:
        el = stated.parent
        # Walk forward to first element with useful text
        for _ in range(12):
            el = el.find_next()
            if not el:
                break
            t = txt(el)
            if 15 <= len(t) <= 400:
                return t
    # Fallback: title
    return title

def parse_fact_page(url: str, year: int, delay: float) -> Optional[FactItem]:
    soup = soup_get(url, delay)

    # Title
    h1 = soup.find("h1")
    title = txt(h1)

    # Full page text (for regex parsing)
    page_text = soup.get_text(" ", strip=True)

    # Rating: try "We rate ..." in body text; fallback to badge alt
    rating = parse_rating_from_page_text(page_text)
    if not rating:
        badge = soup.find("img", alt=re.compile(
            r"true|mostly true|half true|mostly false|false|pants on fire|flip|flop|no flip", re.I))
        if badge and badge.get("alt"):
            rating = badge["alt"].strip().title()

    # Speaker
    speaker = extract_speaker(soup, url)

    # Claim text (from just after "stated on ...")
    claim_text = extract_claim_text(soup, title)

    # Statement date: "stated on Month D, YYYY"
    statement_date = None
    m2 = re.search(r"\bstated on ([A-Za-z]+ \d{1,2}, \d{4})", page_text, re.I)
    if m2:
        statement_date = m2.group(1)

    # Article date: "By Name • Month D, YYYY" or "By Name Month D, YYYY"
    article_date = None
    m3 = re.search(r"\bBy\s+[A-Za-z .'-]+\s+(?:•\s+)?([A-Za-z]+ \d{1,2}, \d{4})", page_text)
    if m3:
        article_date = m3.group(1)

    return FactItem(
        year=year,
        title=title,
        claim_text=claim_text,
        speaker=speaker,
        statement_date=statement_date,
        rating=(rating or ""),
        article_date=article_date,
        url=url
    )

def scrape_year(year: int, target_ratings: Set[str], delay: float) -> List[FactItem]:
    # Convert desired ratings → slugs to minimize list pages we hit
    rating_slugs = []
    for r in target_ratings:
        s = RATING_TO_SLUG.get(r.lower())
        if s:
            rating_slugs.append(s)
    # If any mapping missing, we’ll still filter by rating after page parse,
    # but the list page crawl uses only known slugs.

    urls = extract_list_urls_for(year, rating_slugs, delay)
    results: List[FactItem] = []
    seen = set()
    targets_lower = {r.lower() for r in target_ratings}

    for url in urls:
        if url in seen:
            continue
        seen.add(url)
        try:
            item = parse_fact_page(url, year, delay)
            if item and item.rating:
                # Keep only target ratings (case-insensitive exact match)
                if item.rating.lower() in targets_lower:
                    results.append(item)
        except Exception:
            # Continue on individual failures
            pass
    return results

def main():
    parser = argparse.ArgumentParser(description="PolitiFact fact-checks → JSON")
    parser.add_argument("--start-year", type=int, required=True, help="first year (e.g., 2020)")
    parser.add_argument("--end-year", type=int, required=True, help="last year (e.g., 2025)")
    parser.add_argument("--ratings", type=str, default="True,False",
                        help='comma-separated ratings (default: "True,False")')
    parser.add_argument("--per-year", action="store_true",
                        help="write one JSON per year (instead of one combined file)")
    parser.add_argument("--delay", type=float, default=0.9,
                        help="seconds to sleep between requests (default 0.9)")
    args = parser.parse_args()

    years = list(range(args.start_year, args.end_year + 1))
    target_ratings = {r.strip() for r in args.ratings.split(",") if r.strip()}

    if args.per_year:
        for y in years:
            items = scrape_year(y, target_ratings, args.delay)
            out = f"politifact_{'_'.join(r.replace(' ','-').lower() for r in sorted(target_ratings))}_{y}.json"
            with open(out, "w", encoding="utf-8") as f:
                json.dump([asdict(it) for it in items], f, indent=2, ensure_ascii=False)
            print(f"[OK] {y}: wrote {len(items)} items to {out}")
    else:
        all_items = []
        for y in years:
            items = scrape_year(y, target_ratings, args.delay)
            all_items.extend([asdict(it) for it in items])
        out = f"politifact_{'_'.join(r.replace(' ','-').lower() for r in sorted(target_ratings))}_{years[0]}_{years[-1]}.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(all_items, f, indent=2, ensure_ascii=False)
        print(f"[OK] {years[0]}–{years[-1]}: wrote {len(all_items)} items to {out}")

if __name__ == "__main__":
    main()
