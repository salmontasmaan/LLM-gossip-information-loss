"""scrape.py - download GOV.UK pages with requests + BeautifulSoup and turn them into clean
sentence lists.
Usage:  python scrape.py            keep pages already in data/docs.json, download only URLs not saved yet
        python scrape.py --refresh  re-download everything (ids are renumbered, so start a fresh results file)
GOV.UK content is published under the Open Government Licence v3.0."""
import argparse
import json
import re
import time
from datetime import date

import requests
from bs4 import BeautifulSoup

import config
from metrics import extract_anchors, split_sentences


def extract_doc(html: str, url: str):
    """Parse one page. Returns a dict, or None if the page is unsuitable for the experiment."""
    soup = BeautifulSoup(html, "html.parser")
    main = soup.select_one("main#content") or soup.find("main") or soup.body   # GOV.UK main content region
    if main is None:
        return None
    # remove page furniture that is not guidance content
    for tag in main.select("script, style, nav, footer, .gem-c-contents-list, "
                           ".gem-c-feedback, .gem-c-print-link, [role=complementary]"):
        tag.decompose()                       # decompose() deletes the element from the tree
    h1 = main.find("h1")
    title = h1.get_text(" ", strip=True) if h1 else url

    lines = []
    for el in main.select("p, li, tr"):       # paragraphs, list items, table rows carry the facts
        if el.name == "p" and el.find_parent("li"):
            continue                          # paragraph inside a list item: the <li> already has it
        if el.name == "tr":                   # flatten a table row to "cell - cell - cell"
            text = " - ".join(c.get_text(" ", strip=True) for c in el.find_all(["th", "td"]))
        else:
            text = el.get_text(" ", strip=True)
        text = re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()   # collapse whitespace / nbsp
        if text and text[-1] not in ".!?:":
            text += "."                       # make list items and rows proper sentences
        lines.append(text)

    sentences, seen, words = [], set(), 0
    for s in split_sentences("\n".join(lines)):
        if len(s.split()) < 4 or s in seen:   # drop fragments and exact duplicates
            continue
        if words + len(s.split()) > config.MAX_DOC_WORDS:
            break                             # truncate at a sentence boundary
        seen.add(s)
        sentences.append(s)
        words += len(s.split())

    if len(sentences) < config.MIN_SENTENCES:                      # too short to shard across agents
        return None
    if len(extract_anchors(" ".join(sentences))) < config.MIN_ANCHORS:   # too few measurable facts
        return None
    return {"url": url, "title": title, "sentences": sentences}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download every page and renumber the ids")
    args = ap.parse_args()

    # pages already saved stay exactly as they are: same ids, same text, so earlier results remain valid
    docs = []
    if config.DOCS_PATH.exists() and not args.refresh:
        docs = json.loads(config.DOCS_PATH.read_text(encoding="utf-8"))
    have = {d["url"] for d in docs}
    next_id = max((int(d["id"][3:]) for d in docs), default=-1) + 1   # 'doc07' -> 7, so new ids continue from 8

    session = requests.Session()
    session.headers["User-Agent"] = config.USER_AGENT   # identify ourselves
    added = 0
    for url in config.SEED_URLS:
        if url in have:
            print(f"KEEP {url}: already saved")
            continue
        try:
            r = session.get(url, timeout=20)
            r.raise_for_status()              # raise on 404/500 so we can skip bad URLs
        except requests.RequestException as e:
            print(f"SKIP {url}: {e}")
            continue
        doc = extract_doc(r.text, url)
        if doc is None:
            print(f"SKIP {url}: too short / too few numbers")
        else:
            doc["id"] = f"doc{next_id:02d}"
            doc["retrieved"] = date.today().isoformat()      # for the licence/attribution statement
            next_id += 1
            added += 1
            docs.append(doc)
            print(f"OK   {url}: {len(doc['sentences'])} sentences (new, {doc['id']})")
        time.sleep(config.REQUEST_DELAY_S)    # be polite between requests
    config.DOCS_PATH.write_text(json.dumps(docs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(docs)} documents to {config.DOCS_PATH} ({added} new)")
    if len(docs) < config.MIN_PAGES:
        print(f"WARNING: {len(docs)} pages is below the {config.MIN_PAGES} needed for the hypothesis tests to be able to "
              f"reject after Holm correction. Uncomment backup URLs in config.py or add more, then run again.")


if __name__ == "__main__":
    main()