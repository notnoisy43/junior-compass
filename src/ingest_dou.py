"""Ingestion: DOU Jobs (jobs.dou.ua) -> data/raw/dou/<date>/*.jsonl

For each category and experience bucket we read the public vacancy list and its
own "load more" endpoint (allowed by robots.txt). Optionally we also fetch each
vacancy page for the full description. Requests are rate limited.

Usage:
    python src/ingest_dou.py                 # list pages only (~3-5k postings, ~10 min)
    python src/ingest_dou.py --details       # also fetch full descriptions (slow, 1 req/s)
"""
import argparse
import datetime as dt
import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from config import DOU_DELAY, RAW, USER_AGENT

BASE = "https://jobs.dou.ua/vacancies/"
EXP_BUCKETS = ["0-1", "1-3", "3-5", "5plus"]


def get_categories(s):
    soup = BeautifulSoup(s.get(BASE, timeout=30).text, "lxml")
    return [o.get("value") for o in soup.select("select option") if o.get("value")]


def parse_items(html, category, exp):
    soup = BeautifulSoup(html, "lxml")
    out = []
    for li in soup.select("li.l-vacancy"):
        a = li.select_one("a.vt")
        if not a:
            continue
        url = a["href"].split("?")[0]
        m = re.search(r"/vacancies/(\d+)/", url)
        comp = li.select_one("a.company")
        sal = li.select_one("span.salary")
        cities = li.select_one("span.cities")
        date = li.select_one("div.date")
        info = li.select_one("div.sh-info")
        out.append({
            "source": "dou",
            "id": m.group(1) if m else url,
            "url": url,
            "title": a.get_text(" ", strip=True),
            "company": comp.get_text(" ", strip=True) if comp else None,
            "salary_raw": sal.get_text(" ", strip=True) if sal else None,
            "cities_raw": cities.get_text(" ", strip=True) if cities else None,
            "date_raw": date.get_text(" ", strip=True) if date else None,
            "short_desc": info.get_text(" ", strip=True) if info else None,
            "category": category,
            "exp_bucket": exp,
            "hot": "__hot" in (li.get("class") or []),
        })
    return out


def crawl_list(s, category, exp):
    params = {"category": category}
    if exp:
        params["exp"] = exp
    r = s.get(BASE, params=params, timeout=30)
    items = parse_items(r.text, category, exp)
    token = s.cookies.get("csrftoken")
    count = len(items)
    while token:
        time.sleep(DOU_DELAY)
        x = s.post(BASE + "xhr-load/", params=params,
                   data={"csrfmiddlewaretoken": token, "count": count},
                   headers={"Referer": r.url, "X-Requested-With": "XMLHttpRequest"}, timeout=30)
        if x.status_code != 200:
            break
        j = x.json()
        new = parse_items(j.get("html", ""), category, exp)
        items += new
        count += len(new)
        if j.get("last") or not new:
            break
    return items


def fetch_details(s, rec):
    soup = BeautifulSoup(s.get(rec["url"], timeout=30).text, "lxml")
    body = soup.select_one("div.b-typo.vacancy-section")
    place = soup.select_one("div.sh-info span.place")
    rec["description"] = body.get_text("\n", strip=True) if body else None
    rec["place_full"] = place.get_text(" ", strip=True) if place else None
    return rec


def fetch_all_details(s, out_dir, seen):
    """Fetch vacancy pages, appending each one to details.jsonl as we go.

    Already fetched ids are skipped, so an interrupted run can simply be restarted.
    """
    cache = out_dir / "details.jsonl"
    done = {}
    if cache.exists():
        for line in open(cache, encoding="utf-8"):
            d = json.loads(line)
            done[d["id"]] = d
    todo = [r for r in seen.values() if r["id"] not in done]
    print(f"details: {len(done)} cached, {len(todo)} to fetch")
    with open(cache, "a", encoding="utf-8") as f:
        for i, rec in enumerate(todo):
            try:
                fetch_details(s, rec)
                d = {"id": rec["id"], "description": rec.get("description"), "place_full": rec.get("place_full")}
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
                f.flush()
                done[rec["id"]] = d
            except Exception as e:
                print(f"[warn] details {rec['url']}: {e}")
            if i % 100 == 0:
                print(f"details {i}/{len(todo)}", flush=True)
            time.sleep(DOU_DELAY)
    for rec in seen.values():
        rec.update({k: v for k, v in done.get(rec["id"], {}).items() if k != "id"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--details", action="store_true")
    ap.add_argument("--details-only", metavar="YYYY-MM-DD",
                    help="skip the list crawl; fetch descriptions for an existing ingest_date partition")
    ap.add_argument("--categories", nargs="*")
    args = ap.parse_args()

    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})

    if args.details_only:
        out_dir = RAW / "dou" / f"ingest_date={args.details_only}"
        seen = {}
        for line in open(out_dir / "vacancies_list.jsonl", encoding="utf-8"):
            rec = json.loads(line)
            seen[rec["id"]] = rec
        fetch_all_details(s, out_dir, seen)
        write_final(out_dir, seen)
        return

    cats = args.categories or get_categories(s)
    today = dt.date.today().isoformat()
    out_dir = RAW / "dou" / f"ingest_date={today}"
    out_dir.mkdir(parents=True, exist_ok=True)

    seen = {}
    for c in cats:
        for exp in EXP_BUCKETS:
            try:
                items = crawl_list(s, c, exp)
            except Exception as e:  # keep going, log and continue
                print(f"[warn] {c}/{exp}: {e}")
                continue
            for it in items:
                # a posting can appear in several buckets; keep the lowest experience
                seen.setdefault(it["id"], it)
            print(f"{c:22s} exp={exp:6s} {len(items):5d} postings | total unique {len(seen)}")
            time.sleep(DOU_DELAY)

    with open(out_dir / "vacancies_list.jsonl", "w", encoding="utf-8") as f:  # checkpoint
        for rec in seen.values():
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if args.details:
        fetch_all_details(s, out_dir, seen)
    write_final(out_dir, seen)


def write_final(out_dir, seen):
    fn = out_dir / "vacancies.jsonl"
    with open(fn, "w", encoding="utf-8") as f:
        for rec in seen.values():
            rec["ingested_at"] = dt.datetime.now().isoformat(timespec="seconds")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"saved {len(seen)} postings -> {fn}")


if __name__ == "__main__":
    main()
