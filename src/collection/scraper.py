"""
Indian ethnic wear scraper templates.

This module is intentionally written as a *template* with rate limiting and
robots.txt awareness. It demonstrates production-grade scraping practices
(retries, polite delays, structured logging). Replace selectors with the
target site's current DOM before running, and only scrape sources that
permit it under their Terms of Service.
"""
from __future__ import annotations
import argparse, json, time, hashlib, logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("scraper")

UA = "IndianVTONDatasetBot/0.1 (+research; contact: you@example.com)"
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset"

CATEGORIES = ["kurti","saree","lehenga","salwar_suit","anarkali","coord_set","dress","top"]

SOURCES = {
    "myntra": {"base":"https://www.myntra.com","search":"/{q}"},
    "ajio":   {"base":"https://www.ajio.com",  "search":"/search/?text={q}"},
    "meesho": {"base":"https://www.meesho.com","search":"/search?q={q}"},
}

@dataclass
class ProductRecord:
    image_id: str
    category: str
    source: str
    source_url: str
    image_url: str
    title: str
    price: str | None
    saved_path: str

def robots_allows(base: str, path: str = "/") -> bool:
    rp = RobotFileParser()
    rp.set_url(urljoin(base, "/robots.txt"))
    try:
        rp.read()
        return rp.can_fetch(UA, urljoin(base, path))
    except Exception:
        log.warning("robots.txt unreachable for %s — defaulting to deny", base)
        return False

def polite_get(url: str, *, retries: int = 3, backoff: float = 1.5) -> requests.Response | None:
    headers = {"User-Agent": UA, "Accept":"text/html,image/*"}
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=headers, timeout=15)
            if r.status_code == 200:
                return r
            log.warning("HTTP %s for %s", r.status_code, url)
        except requests.RequestException as e:
            log.warning("request error: %s", e)
        time.sleep(backoff * (attempt + 1))
    return None

def hash_id(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()[:12]

def parse_listing(html: str, base: str) -> Iterable[tuple[str,str,str|None]]:
    """Yield (product_url, image_url, title). Selectors are placeholders."""
    soup = BeautifulSoup(html, "lxml")
    for card in soup.select("li.product-base, .product-card, div[data-product]"):
        a = card.find("a", href=True)
        img = card.find("img", src=True) or card.find("img", attrs={"data-src": True})
        if not (a and img):
            continue
        src = img.get("src") or img.get("data-src")
        if not src:
            continue
        yield urljoin(base, a["href"]), urljoin(base, src), (img.get("alt") or "").strip()

def save_image(url: str, dest: Path) -> bool:
    r = polite_get(url)
    if not r or "image" not in r.headers.get("Content-Type",""):
        return False
    dest.write_bytes(r.content)
    return True

def scrape(source: str, category: str, limit: int = 100, delay: float = 1.0) -> list[ProductRecord]:
    cfg = SOURCES[source]; base = cfg["base"]
    if not robots_allows(base, "/"):
        log.error("robots.txt disallows scraping %s — aborting.", base)
        return []
    search_url = urljoin(base, cfg["search"].format(q=category.replace("_","-")))
    log.info("Fetching %s", search_url)
    r = polite_get(search_url)
    if not r:
        return []
    out_dir = DATA / category; out_dir.mkdir(parents=True, exist_ok=True)
    records: list[ProductRecord] = []
    for product_url, img_url, title in parse_listing(r.text, base):
        if len(records) >= limit: break
        iid = f"{category}_{hash_id(img_url)}.jpg"
        path = out_dir / iid
        if path.exists():
            continue
        if save_image(img_url, path):
            records.append(ProductRecord(iid, category, source, product_url, img_url, title, None, str(path)))
            log.info("  saved %s", iid)
        time.sleep(delay)
    return records

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=SOURCES.keys(), required=True)
    ap.add_argument("--category", choices=CATEGORIES, required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--delay", type=float, default=1.0)
    args = ap.parse_args()

    records = scrape(args.source, args.category, args.limit, args.delay)
    meta = DATA / "metadata"; meta.mkdir(parents=True, exist_ok=True)
    out = meta / f"{args.source}_{args.category}.jsonl"
    with out.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(asdict(rec)) + "\n")
    log.info("Wrote %d records → %s", len(records), out)

if __name__ == "__main__":
    main()
