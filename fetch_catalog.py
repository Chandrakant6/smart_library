"""Fetch real books from Open Library directly into catalog.sql and SQLite.

    python fetch_catalog.py --target 350 --contact you@school.edu

Caches API responses under .ol_cache/ so interrupted runs resume cleanly.
Writes catalog.sql and inserts directly into library.db (no CSV files).
"""
import argparse, json, os, random, re, sqlite3, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

import db

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, ".ol_cache")

# (subject_query, audience)
SUBJECT_POOLS = [
    ("mystery fiction", "adult"),
    ("science fiction", "adult"),
    ("fantasy", "adult"),
    ("historical fiction", "adult"),
    ("romance", "adult"),
    ("thrillers", "adult"),
    ("biography", "adult"),
    ("world history", "adult"),
    ("popular science", "adult"),
    ("psychology", "adult"),
    ("self-improvement", "adult"),
    ("cooking", "adult"),
    ("young adult fiction", "teen"),
    ("dystopian fiction", "teen"),
    ("teen fantasy", "teen"),
    ("children's fiction", "children"),
    ("picture books", "children"),
    ("juvenile fantasy", "children"),
]

NOISY_SUBJ_RE = re.compile(
    r"^(nyt:|accessible book|protected daisy|in library|overdrive|large type|"
    r"open library|staff picks|internet archive|reading level|lexile|fic\d+)",
    re.I,
)
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
REF_LINE_RE = re.compile(r"\(\[source\]\[.*?\]\)|\[\d+\]:\s*https?://\S+", re.I)


def _clean_text(s) -> str:
    if not isinstance(s, str) or not s:
        return ""
    s = MD_LINK_RE.sub(r"\1", s)
    s = REF_LINE_RE.sub("", s)
    s = re.sub(r"https?://\S+", "", s)
    s = re.sub(r"[*_`#>-]{2,}", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _extract_description(work: dict) -> str:
    desc = work.get("description")
    if isinstance(desc, dict):
        desc = desc.get("value", "")
    if not isinstance(desc, str):
        return ""
    text = _clean_text(desc)
    # Trim trailing "----------" / source notes often appended on Open Library
    for sep in ("----------", "Contains:", "Preceded by:", "Followed by:"):
        if sep in text:
            head = text.split(sep, 1)[0].strip()
            if len(head) >= 50:
                text = head
    if len(text) > 700:
        cut = text[:700].rsplit(".", 1)[0].strip()
        text = (cut + ".") if len(cut) >= 120 else text[:697].rsplit(" ", 1)[0] + "..."
    return text


def _pick_subjects(raw_subjects: list[str]) -> list[str]:
    seen, out = set(), []
    for raw in raw_subjects or []:
        s = re.sub(r"\s+", " ", str(raw)).strip(" .,;")
        if not s or len(s) > 45 or NOISY_SUBJ_RE.search(s):
            continue
        low = s.lower()
        if low in ("fiction", "general", "nonfiction", "novels", "literature"):
            continue
        if low not in seen:
            seen.add(low)
            out.append(s)
        if len(out) >= 6:
            break
    return out


def _pick_isbn(isbns: list[str]) -> str:
    if not isbns:
        return ""
    for code in isbns:
        c = str(code).strip()
        if len(c) == 13 and c.isdigit():
            return c
    for code in isbns:
        c = str(code).strip()
        if len(c) == 10:
            return c
    return str(isbns[0]).strip()


def _infer_audience(subjects: list[str], fallback: str) -> str:
    joined = " | ".join(subjects).lower()
    if any(k in joined for k in ("picture book", "juvenile", "children's", "early reader", "middle grade")):
        return "children"
    if any(k in joined for k in ("young adult", "teenage", "teen fiction", "high school")):
        return "teen"
    return fallback


def _get_json(session: requests.Session, url: str, cache_name: str, params=None) -> dict | None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, cache_name)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, json.JSONDecodeError):
            pass
    for attempt in range(3):
        try:
            r = session.get(url, params=params, timeout=20)
            if r.status_code == 429:
                time.sleep(2.0 * (attempt + 1))
                continue
            if r.status_code >= 400:
                return None
            data = r.json()
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            return data
        except requests.RequestException:
            time.sleep(0.8 * (attempt + 1))
    return None


def fetch_pool(session: requests.Session, subject: str, audience: str, per_pool: int) -> list[dict]:
    slug = re.sub(r"[^a-z0-9]+", "_", subject.lower()).strip("_")
    data = _get_json(
        session,
        "https://openlibrary.org/search.json",
        f"search_{slug}_{per_pool}.json",
        params={
            "q": f'subject:"{subject}" language:eng',
            "sort": "readinglog",
            "limit": per_pool,
            "fields": "key,title,author_name,subject,isbn,readinglog_count,edition_count",
        },
    )
    if not data:
        return []
    docs = []
    for d in data.get("docs", []):
        key = d.get("key", "")
        if not key.startswith("/works/"):
            continue
        docs.append((key.split("/")[-1], d, audience))
    return docs


def fetch_work(session: requests.Session, work_id: str, doc: dict, fallback_aud: str) -> dict | None:
    work = _get_json(session, f"https://openlibrary.org/works/{work_id}.json", f"work_{work_id}.json")
    if not work:
        return None
    title = _clean_text(doc.get("title") or work.get("title") or "")
    authors = doc.get("author_name") or []
    author = _clean_text(authors[0]) if authors else ""
    if not title or not author:
        return None
    desc = _extract_description(work)
    if len(desc) < 50:
        return None
    raw_subj = list(work.get("subjects") or []) + list(doc.get("subject") or [])
    subjects = _pick_subjects(raw_subj)
    if not subjects:
        return None
    aud = _infer_audience(raw_subj, fallback_aud)
    series_raw = work.get("series") or []
    first_series = series_raw[0] if isinstance(series_raw, list) and series_raw else ""
    if isinstance(first_series, dict):
        first_series = first_series.get("name", "")
    series = _clean_text(first_series)
    return {
        "id": work_id,
        "title": title,
        "author": author,
        "subjects": ";".join(subjects),
        "description": desc,
        "audience": aud,
        "checkouts": int(doc.get("readinglog_count") or doc.get("edition_count") or 0),
        "series": series,
        "isbn": _pick_isbn(doc.get("isbn") or []),
    }


def _sql_str(v) -> str:
    s = "" if v is None else str(v)
    return "'" + s.replace("'", "''") + "'"


def _assign_copies(books: list[dict]):
    rng = random.Random(42)
    for b in books:
        b["copies"] = 2 if rng.random() >= 0.75 else 1


def write_sql(books: list[dict], sql_out: str):
    with open(sql_out, "w", encoding="utf-8") as fh:
        fh.write(f"-- Smart Library Catalog SQL Dataset ({len(books)} works)\n")
        fh.write("-- Auto-loaded on first run by db.py when the books table is empty.\n\n")
        for b in books:
            vals = ", ".join(
                _sql_str(b[k]) for k in ("id", "title", "author", "subjects", "description", "audience", "series", "isbn")
            ) + f", {int(b['checkouts'])}, {int(b['copies'])}"
            fh.write(
                "INSERT OR IGNORE INTO books(id,title,author,subjects,description,audience,series,isbn,base_checkouts,copies)"
                f" VALUES({vals});\n"
            )


def write_db(books: list[dict], db_path: str):
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        conn.executescript(db.SCHEMA)
        conn.executemany(
            "INSERT OR IGNORE INTO books(id,title,author,subjects,description,audience,series,isbn,base_checkouts,copies)"
            " VALUES(?,?,?,?,?,?,?,?,?,?)",
            [(b["id"], b["title"], b["author"], b["subjects"], b["description"],
              b["audience"], b["series"], b["isbn"], int(b["checkouts"]), int(b["copies"])) for b in books],
        )
        db._seed_demo_loans(conn)
        db._ensure_admin(conn)
        conn.commit()
    finally:
        conn.close()


def main():
    ap = argparse.ArgumentParser(description="Fetch real book catalog from Open Library into SQL.")
    ap.add_argument("--target", type=int, default=350, help="Approximate target number of books")
    ap.add_argument("--contact", default="librarian@example.org", help="Contact email for User-Agent")
    ap.add_argument("--sql-out", default=db.SQL_CATALOG_PATH, help="Output SQL dataset path")
    ap.add_argument("--db", default=db.DB_PATH, help="Target SQLite database path (empty to skip)")
    args = ap.parse_args()

    session = requests.Session()
    session.headers.update({"User-Agent": f"SmartLibraryRecommender/1.0 ({args.contact})"})

    per_pool = max(25, (args.target * 2) // len(SUBJECT_POOLS))
    pool_lists = []
    for subj, aud in SUBJECT_POOLS:
        docs = fetch_pool(session, subj, aud, per_pool)
        pool_lists.append(docs)
        print(f"Pool '{subj}' ({aud}): {len(docs)} candidates")

    # Interleave across subject pools so adult/teen/children stay balanced.
    candidates = {}
    max_len = max((len(p) for p in pool_lists), default=0)
    for idx in range(max_len):
        for p in pool_lists:
            if idx < len(p):
                wid, doc, a = p[idx]
                candidates.setdefault(wid, (doc, a))

    books = []
    seen_title_author = set()
    items = list(candidates.items())
    chunk_size = 32
    with ThreadPoolExecutor(max_workers=8) as ex:
        for start in range(0, len(items), chunk_size):
            if len(books) >= args.target:
                break
            chunk = items[start:start + chunk_size]
            futs = [ex.submit(fetch_work, session, wid, doc, aud) for wid, (doc, aud) in chunk]
            for fut in as_completed(futs):
                row = fut.result()
                if not row:
                    continue
                ta = (row["title"].lower(), row["author"].lower())
                if ta in seen_title_author:
                    continue
                seen_title_author.add(ta)
                books.append(row)
                if len(books) >= args.target:
                    break

    books.sort(key=lambda b: (-b["checkouts"], b["title"]))
    _assign_copies(books)
    if args.sql_out:
        write_sql(books, args.sql_out)
    if args.db:
        write_db(books, args.db)
    print(f"Wrote {len(books)} books to {args.sql_out}"
          + (f" and {args.db}" if args.db else ""))


if __name__ == "__main__":
    main()
