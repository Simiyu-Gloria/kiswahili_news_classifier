"""
STEP 2a - COLLECT THE 2026 TEST SET (article text from URLs)
Project : Kiswahili News Topic Classification

Why this script?
  Our own 2026 test set lets us check whether a model trained on older
  BBC Swahili articles (MasakhaNEWS) still works on news published in 2026
  (RQ1) and on Kenyan / Tanzanian outlets (RQ2). Copy-pasting ~140 articles
  by hand is slow and error-prone, so this script fetches them for us.

What YOU do:
  1. Browse the outlets and paste article URLs into data/raw/urls_2026.csv
     (columns: url, outlet, country). Aim for ~20 articles per topic.
  2. Run:  python 02a_collect_2026.py
  3. Run:  python 02a_collect_2026.py --sheets sam gloria member3
     -> creates one blank labelling sheet per annotator in data/annotation/

What the script does:
  - fetches each page politely (checks robots.txt, waits between requests)
  - extracts headline, publication date and article body (trafilatura library)
  - skips URLs it has already collected, so it can be re-run safely
  - warns about articles that are not from 2026 or are suspiciously short
  - saves everything to data/raw/swa_2026_collection.csv

IMPORTANT: this script does NOT assign topics. Labels must come from the
group (see docs/annotation_guidelines.md) so we can measure agreement.
"""

import argparse
import time
import urllib.robotparser
from urllib.parse import urlparse

import pandas as pd
import requests
import trafilatura

import config
import utils

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
URLS_CSV = config.RAW_DIR / "urls_2026.csv"                 # input: your URL list
COLLECTION_CSV = config.RAW_DIR / "swa_2026_collection.csv"  # output: fetched articles
SHEETS_DIR = config.DATA_DIR / "annotation"                  # output: labelling sheets

DELAY_SECONDS = 3   # pause between requests so we don't overload news sites
MIN_WORDS = 80      # articles shorter than this are probably not full articles
# identify ourselves honestly to the website
USER_AGENT = "Mozilla/5.0 (Strathmore MSc NLP student project; academic use)"


# ---------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------
_robots_cache = {}   # one robots.txt parser per website, so we fetch it only once


def allowed_by_robots(url):
    """Check the site's robots.txt: does it allow automated access to this URL?
    Being a polite scraper is both good practice and worth a line in the paper."""
    parts = urlparse(url)
    root = f"{parts.scheme}://{parts.netloc}"
    if root not in _robots_cache:
        parser = urllib.robotparser.RobotFileParser(root + "/robots.txt")
        try:
            parser.read()
        except Exception:
            parser = None          # robots.txt unreachable -> treat as allowed
        _robots_cache[root] = parser
    parser = _robots_cache[root]
    return True if parser is None else parser.can_fetch(USER_AGENT, url)


def fetch_html(url):
    """Download the raw HTML of one page (raises an error if it fails)."""
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
    response.raise_for_status()     # turns HTTP errors (404, 403...) into exceptions
    response.encoding = response.apparent_encoding  # get Kiswahili characters right
    return response.text


def parse_article(html, url):
    """Pull headline, date and body text out of a news page's HTML.

    trafilatura is a library designed for exactly this: it finds the main
    article text and ignores menus, adverts, comments and footers.
    Returns a dict, or None if no article text was found."""
    extracted = trafilatura.bare_extraction(html, url=url, with_metadata=True,
                                            include_comments=False,
                                            include_tables=False)
    if not extracted:
        return None
    # newer trafilatura versions return an object, older ones a dict
    data = extracted if isinstance(extracted, dict) else extracted.as_dict()
    if not data.get("text"):
        return None
    return {
        "headline": utils.clean_text(data.get("title") or ""),
        "pub_date": data.get("date") or "",           # YYYY-MM-DD when available
        "text": utils.clean_text(data["text"]),
    }


# ---------------------------------------------------------------
# Main job 1: collect articles from the URL list
# ---------------------------------------------------------------
def collect():
    utils.ensure_dirs()
    if not URLS_CSV.exists():
        # first run: create an empty template for the group to fill in
        pd.DataFrame(columns=["url", "outlet", "country"]).to_csv(URLS_CSV, index=False)
        print(f"Created {URLS_CSV}. Paste article URLs into it, then run again.")
        return

    urls = pd.read_csv(URLS_CSV).dropna(subset=["url"])
    urls["url"] = urls["url"].str.strip()
    urls = urls.drop_duplicates(subset=["url"])

    # load what we already have, so re-running only fetches NEW urls
    if COLLECTION_CSV.exists():
        collected = pd.read_csv(COLLECTION_CSV)
    else:
        collected = pd.DataFrame(columns=["id", "url", "outlet", "country",
                                          "pub_date", "headline", "text"])
    done = set(collected["url"])
    todo = urls[~urls["url"].isin(done)]
    print(f"{len(urls)} URLs in list | {len(done)} already collected | {len(todo)} to fetch")

    new_rows, failed = [], []
    # next id = highest existing A-number + 1 (NOT the row count: after
    # deleting rows, counting would re-use an id that already exists)
    a_ids = collected["id"].astype(str).str.extract(r"^A(\d+)$")[0].dropna()
    next_id = int(a_ids.astype(int).max()) + 1 if len(a_ids) else 1
    for _, row in todo.iterrows():
        url = row["url"]
        if not allowed_by_robots(url):
            failed.append((url, "blocked by robots.txt"))
            continue
        try:
            article = parse_article(fetch_html(url), url)
        except Exception as error:
            failed.append((url, str(error)[:80]))
            article = None
        else:
            if article is None:
                failed.append((url, "no article text found"))
        if article:
            new_rows.append({"id": f"A{next_id:03d}", "url": url,
                             "outlet": row.get("outlet", ""),
                             "country": row.get("country", ""), **article})
            next_id += 1
            print(f"  ok  {new_rows[-1]['id']}  {article['headline'][:60]}")
        time.sleep(DELAY_SECONDS)   # be polite

    if new_rows:
        collected = pd.concat([collected, pd.DataFrame(new_rows)], ignore_index=True)
        collected.to_csv(COLLECTION_CSV, index=False)

    # ---- quality report ------------------------------------------------
    print(f"\nSaved {len(collected)} articles to {COLLECTION_CSV}")
    if failed:
        print(f"\n{len(failed)} URLs failed (copy these articles by hand if needed):")
        for url, reason in failed:
            print(f"  - {url}  ->  {reason}")
    not_2026 = collected[~collected["pub_date"].astype(str).str.startswith("2026")]
    if len(not_2026):
        print(f"\nCHECK DATES - {len(not_2026)} articles are not dated 2026 "
              f"(or have no date): {list(not_2026['id'])}")
    words = collected["text"].astype(str).str.split().str.len()
    short = collected[words < MIN_WORDS]
    if len(short):
        print(f"\nCHECK TEXT - {len(short)} articles have < {MIN_WORDS} words "
              f"(maybe cut off or a paywall): {list(short['id'])}")
    print("\nArticles per outlet:\n", collected["outlet"].value_counts().to_string())


# ---------------------------------------------------------------
# Main job 2: make one blank labelling sheet per annotator
# ---------------------------------------------------------------
def make_sheets(annotators):
    """Each annotator labels in their OWN file without seeing the others'
    labels. Independent labelling is what makes the agreement (kappa) score
    meaningful. The outlet is left out on purpose so it can't bias the label."""
    collected = pd.read_csv(COLLECTION_CSV)
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    sheet = collected[["id", "headline", "text"]].copy()
    sheet["label"] = ""     # annotator types one of config.LABEL_NAMES here
    sheet["notes"] = ""     # optional: reasons for hard cases
    for name in annotators:
        path = SHEETS_DIR / f"labels_{name}.csv"
        if path.exists():
            print(f"Skipped {path} (already exists - not overwriting labels!)")
            continue
        # utf-8-sig so Excel opens Kiswahili text correctly
        sheet.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"Created {path}")
    print("Allowed labels:", ", ".join(config.LABEL_NAMES))


# ---------------------------------------------------------------
# Main job 3: discover article URLs from a section / listing page
# ---------------------------------------------------------------
# Path words that mean "this link is NOT a single news article".
NOT_ARTICLE_WORDS = {"tag", "tags", "author", "authors", "video", "videos",
                     "topics", "category", "categories", "page", "search",
                     "live", "podcast", "podcasts", "photos", "gallery",
                     "login", "subscribe", "about", "contact", "privacy"}


def looks_like_article(path):
    """Guess from a URL path whether it points to one article.
    News sites usually give articles either an /articles/ folder, a long
    hyphenated 'slug' (e.g. /harambee-stars-yashinda-uganda) or a long
    numeric id. Section and menu links are short and generic."""
    segments = [s for s in path.lower().split("/") if s]
    if not segments or NOT_ARTICLE_WORDS & set(segments):
        return False
    last = segments[-1]
    return ("articles" in segments
            or (last.count("-") >= 3 and len(last) >= 20)   # long slug
            or any(ch.isdigit() for ch in last) and len(last) >= 8)  # id


def discover(section_url, outlet, country, limit):
    """Read a section page (e.g. an outlet's 'Michezo' page), find links that
    look like articles on the same website, and append them to urls_2026.csv.
    ALWAYS skim the printed list: remove anything that is not a 2026 article."""
    from lxml import html as lxml_html   # installed together with trafilatura

    utils.ensure_dirs()
    page = lxml_html.fromstring(fetch_html(section_url))
    page.make_links_absolute(section_url)          # turn /x/y into https://site/x/y
    site = urlparse(section_url).netloc.replace("www.", "")

    found = []
    for element, attribute, link, _ in page.iterlinks():
        if element.tag != "a":
            continue
        link = link.split("#")[0].split("?")[0]   # drop #anchors and ?tracking
        link = link.removesuffix(".lite").removesuffix("/amp")  # light/mobile copies
        parts = urlparse(link)
        same_site = parts.netloc.replace("www.", "") == site
        if same_site and looks_like_article(parts.path) and link not in found:
            found.append(link)

    # don't add URLs that are already in the list
    existing = pd.read_csv(URLS_CSV) if URLS_CSV.exists() else \
        pd.DataFrame(columns=["url", "outlet", "country"])
    new = [u for u in found if u not in set(existing["url"])][:limit]

    if new:
        rows = pd.DataFrame({"url": new, "outlet": outlet, "country": country})
        pd.concat([existing, rows], ignore_index=True).to_csv(URLS_CSV, index=False)
    print(f"Found {len(found)} article-like links, added {len(new)} new ones:")
    for u in new:
        print("  ", u)
    if not found:
        print("No article links found - this page may load its content with "
              "JavaScript. Copy URLs by hand for this outlet instead.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Collect the 2026 Kiswahili test set")
    ap.add_argument("--sheets", nargs="+", metavar="NAME",
                    help="create blank labelling sheets for these annotators")
    ap.add_argument("--discover", metavar="SECTION_URL",
                    help="find article links on this section page and add them "
                         "to urls_2026.csv (use with --outlet and --country)")
    ap.add_argument("--outlet", default="", help="outlet name, e.g. 'Taifa Leo'")
    ap.add_argument("--country", default="", help="e.g. Kenya")
    ap.add_argument("--max", type=int, default=10,
                    help="maximum new URLs to add from one page (default 10)")
    args = ap.parse_args()
    if args.sheets:
        make_sheets(args.sheets)
    elif args.discover:
        discover(args.discover, args.outlet, args.country, args.max)
    else:
        collect()
