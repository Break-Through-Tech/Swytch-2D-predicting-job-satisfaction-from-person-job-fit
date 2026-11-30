"""Job listings from a CSV file: load, save to SQLite, match to occupations, score for a user.

Run:
    python -m swytch.listings load data/jobs.csv
Expected CSV columns (header names are flexible, see ALIASES). Only a title is required:
    title, description, company, location, remote, employment_type, department, url, salary_min, salary_max, id
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sqlite3
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable

SOURCE = "csv"
DB_PATH = Path(__file__).resolve().parent.parent / "data" / "listings.db"   # data/ is git-ignored
LOW_CONFIDENCE = 0.2          # TF-IDF similarity below this = weak occupation match

# Accepted header names (case-insensitive, spaces/dashes treated as underscores)
ALIASES = {
    "id": ["id", "job_id", "listing_id", "req_id", "requisition_id"],
    "title": ["title", "job_title", "position", "role", "name"],
    "description": ["description", "job_description", "details", "summary", "responsibilities"],
    "company": ["company", "company_name", "employer", "organization"],
    "location": ["location", "city", "job_location"],
    "remote": ["remote", "is_remote", "work_type", "workplace_type"],
    "employment_terms": ["employment_type", "employment_terms", "job_type", "type"],
    "department": ["department", "team", "category", "function"],
    "url": ["url", "link", "job_url", "apply_url", "posting_url"],
    "salary_min": ["salary_min", "min_salary", "pay_min"],
    "salary_max": ["salary_max", "max_salary", "pay_max"],
    "currency": ["currency"],
    "published_at": ["published_at", "posted_date", "date_posted", "posted"],
}


# ------------------------------------------------------------------ data model
@dataclass
class Listing:
    id: str
    source: str
    title: str
    description: str
    company: str | None = None
    location: str | None = None
    remote: bool | None = None
    employment_terms: str | None = None
    department: str | None = None
    url: str | None = None
    salary_min: int | None = None
    salary_max: int | None = None
    currency: str | None = None
    published_at: str | None = None
    updated_at: str | None = None


class _TextExtractor(HTMLParser):
    BLOCK = {"br", "p", "li", "div", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        self.parts.append(data)


def html_to_text(html: str | None) -> str:
    """Strip HTML (CSV exports often contain it) and tidy whitespace."""
    if not html:
        return ""
    p = _TextExtractor()
    p.feed(html)
    text = "".join(p.parts).replace("\xa0", " ")
    return re.sub(r"\n\s*\n+", "\n", re.sub(r"[ \t]+", " ", text)).strip()


# ------------------------------------------------------------------ CSV loading
class ListingsCsvError(ValueError):
    pass


def _norm(h: str) -> str:
    return re.sub(r"[\s\-]+", "_", (h or "").strip().lower())


def _parse_bool(v: str | None) -> bool | None:
    s = (v or "").strip().lower()
    if not s:
        return None
    if s in {"true", "yes", "y", "1", "remote"}:
        return True
    if s in {"false", "no", "n", "0", "onsite", "on-site", "on_site", "in-person", "in person"}:
        return False
    return "remote" in s and "hybrid" not in s and "on" not in s.replace("remote", "")


def _parse_int(v: str | None) -> int | None:
    s = re.sub(r"[^\d.]", "", (v or "").replace(",", ""))
    try:
        return int(float(s)) if s else None
    except ValueError:
        return None


def _stable_id(title: str, company: str | None, location: str | None) -> str:
    key = "|".join((x or "").strip().lower() for x in (title, company, location))
    return "csv-" + hashlib.sha1(key.encode()).hexdigest()[:12]


def load_csv(path: str | Path, source: str = SOURCE) -> tuple[list[Listing], dict]:
    """Read a CSV of jobs into Listings. Returns (listings, report) where report counts what was skipped."""
    with open(path, newline="", encoding="utf-8-sig") as f:     # utf-8-sig handles Excel's BOM
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ListingsCsvError("The CSV has no header row.")
        header = {_norm(h): h for h in reader.fieldnames}
        col = {}
        for field, names in ALIASES.items():
            for n in names:
                if n in header:
                    col[field] = header[n]
                    break
        if "title" not in col:
            raise ListingsCsvError(f"No title column found. Headers seen: {reader.fieldnames}. "
                                   f"Accepted names for title: {ALIASES['title']}")
        listings, seen = [], set()
        report = {"rows": 0, "loaded": 0, "skipped_no_title": 0, "skipped_duplicate": 0,
                  "missing_description": 0, "columns_used": sorted(col)}
        for row in reader:
            report["rows"] += 1
            get = lambda k: (row.get(col[k]) or "").strip() if k in col else ""
            title = get("title")
            if not title:
                report["skipped_no_title"] += 1
                continue
            company, location = get("company") or None, get("location") or None
            lid = get("id") or _stable_id(title, company, location)
            if lid in seen:
                report["skipped_duplicate"] += 1
                continue
            seen.add(lid)
            desc = html_to_text(get("description"))
            if not desc:
                report["missing_description"] += 1
            listings.append(Listing(
                id=lid, source=source, title=title, description=desc, company=company, location=location,
                remote=_parse_bool(get("remote")), employment_terms=get("employment_terms") or None,
                department=get("department") or None, url=get("url") or None,
                salary_min=_parse_int(get("salary_min")), salary_max=_parse_int(get("salary_max")),
                currency=get("currency") or None, published_at=get("published_at") or None))
        report["loaded"] = len(listings)
    return listings, report


# ------------------------------------------------------------------ storage
SCHEMA = """
CREATE TABLE IF NOT EXISTS listings (
  source TEXT NOT NULL, id TEXT NOT NULL, title TEXT, company TEXT, location TEXT, remote INTEGER,
  employment_terms TEXT, department TEXT, description TEXT, url TEXT, salary_min INTEGER, salary_max INTEGER,
  currency TEXT, published_at TEXT, updated_at TEXT, fetched_at REAL, active INTEGER DEFAULT 1,
  profile_id TEXT, match_title TEXT, match_score REAL, matched_at REAL,
  PRIMARY KEY (source, id))"""

_COLS = ["source", "id", "title", "company", "location", "remote", "employment_terms", "department",
         "description", "url", "salary_min", "salary_max", "currency", "published_at", "updated_at"]


class ListingStore:
    def __init__(self, path: Path | str = DB_PATH):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(SCHEMA)

    def save(self, listings: list[Listing], source: str = SOURCE) -> int:
        """Upsert listings; rows from this source that are no longer in the file become inactive.
        If a title changes, the old occupation match is cleared so it gets re-matched."""
        now = time.time()
        with self.conn:
            self.conn.execute("UPDATE listings SET active = 0 WHERE source = ?", (source,))
            for l in listings:
                d = {c: getattr(l, c) for c in _COLS}
                d["remote"] = None if l.remote is None else int(bool(l.remote))
                d["fetched_at"] = now
                names = ", ".join(_COLS) + ", fetched_at, active"
                marks = ", ".join(":" + c for c in _COLS) + ", :fetched_at, 1"
                updates = ", ".join(f"{c}=excluded.{c}" for c in _COLS if c not in ("source", "id"))
                self.conn.execute(
                    f"INSERT INTO listings ({names}) VALUES ({marks}) ON CONFLICT(source, id) DO UPDATE SET "
                    f"{updates}, fetched_at=excluded.fetched_at, active=1, "
                    "profile_id=CASE WHEN listings.title != excluded.title THEN NULL ELSE listings.profile_id END, "
                    "match_title=CASE WHEN listings.title != excluded.title THEN NULL ELSE listings.match_title END, "
                    "match_score=CASE WHEN listings.title != excluded.title THEN NULL ELSE listings.match_score END", d)
        return len(listings)

    def unmatched(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM listings WHERE active=1 AND profile_id IS NULL").fetchall()

    def set_match(self, source, id_, profile_id, match_title, score):
        with self.conn:
            self.conn.execute("UPDATE listings SET profile_id=?, match_title=?, match_score=?, matched_at=? "
                              "WHERE source=? AND id=?", (str(profile_id), match_title, score, time.time(), source, id_))

    def active_matched(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM listings WHERE active=1 AND profile_id IS NOT NULL").fetchall()

    def prune(self, days: int = 30) -> int:
        """Delete inactive listings not seen for `days` days."""
        with self.conn:
            cur = self.conn.execute("DELETE FROM listings WHERE active=0 AND fetched_at < ?",
                                    (time.time() - days * 86400,))
        return cur.rowcount


# ------------------------------------------------------------------ matching and scoring
def _default_matcher() -> Callable[[str], list]:
    from .matching import top_matches          # lazy: needs artifacts/ to exist
    return lambda text: top_matches(text, k=1)


def match_unmatched(store: ListingStore, matcher: Callable[[str], list] | None = None) -> int:
    """Assign each saved listing to its closest occupation profile (title + department)."""
    matcher = matcher or _default_matcher()
    n = 0
    for row in store.unmatched():
        text = f"{row['title']} {row['department'] or ''}".strip()
        best = matcher(text)
        if best:
            pid, title, sim = best[0]
            store.set_match(row["source"], row["id"], pid, title, float(sim))
            n += 1
    return n


def load_and_match(csv_path: str | Path, store: ListingStore, matcher=None) -> dict:
    listings, report = load_csv(csv_path)
    store.save(listings, SOURCE)
    report["newly_matched"] = match_unmatched(store, matcher)
    return report


def rank_for_user(store: ListingStore, values: dict, k: int = 20, remote_only: bool = False,
                  employment_terms: str | None = None, location_contains: str | None = None,
                  min_match: float = 0.0, scoring_module=None) -> list[dict]:
    """Rank saved listings for a user's values. The model scores *occupations*, so every listing in the
    same occupation shares one score; ties are broken by match confidence, then recency."""
    sc = scoring_module
    if sc is None:
        from . import scoring as sc
    occ_scores = sc.score_all(values)
    by_str = {str(i): i for i in occ_scores.index}
    rows = []
    for r in store.active_matched():
        if remote_only and not r["remote"]:
            continue
        if employment_terms and (r["employment_terms"] or "").lower() != employment_terms.lower():
            continue
        if location_contains and location_contains.lower() not in (r["location"] or "").lower():
            continue
        if (r["match_score"] or 0) < min_match or r["profile_id"] not in by_str:
            continue
        rows.append((float(occ_scores[by_str[r["profile_id"]]]), r["match_score"] or 0.0, r["published_at"] or "", r))
    rows.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    out = []
    for score, sim, _, r in rows[:k]:
        pid = by_str[r["profile_id"]]
        bd = sc.breakdown(values, pid)
        out.append({"source": r["source"], "id": r["id"], "title": r["title"], "company": r["company"],
                    "location": r["location"], "remote": None if r["remote"] is None else bool(r["remote"]),
                    "url": r["url"], "matched_occupation": r["match_title"], "match_confidence": sim,
                    "low_confidence": sim < LOW_CONFIDENCE, "label": sc.label(values, pid),
                    "breakdown": bd, "why": sc.explain(bd)})
    return out


# ------------------------------------------------------------------ command line
def main(argv=None):
    ap = argparse.ArgumentParser(description="Load a CSV of jobs, save them, and match them to occupations")
    sub = ap.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("load", help="read a CSV, save the jobs, and match them to occupations")
    l.add_argument("csv_path")
    sub.add_parser("match", help="match any saved, unmatched listings")
    p = sub.add_parser("prune", help="delete stale inactive listings")
    p.add_argument("--days", type=int, default=30)
    args = ap.parse_args(argv)
    store = ListingStore()
    if args.cmd == "load":
        print(load_and_match(args.csv_path, store))
    elif args.cmd == "match":
        print({"newly_matched": match_unmatched(store)})
    else:
        print({"deleted": store.prune(args.days)})


if __name__ == "__main__":
    main()