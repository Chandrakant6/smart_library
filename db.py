"""
SQLite data layer: schema, first-run seeding and shared queries.

Tables: users, sessions, books, copies (copies owned per branch),
loans (issue/return history), holds (reservation queue).
Copies available = copies owned - loans not yet returned.
"""
import csv
import os
import random
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import security

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.getenv("DB_PATH", os.path.join(HERE, "library.db"))
CATALOG_PATH = os.getenv("CATALOG_PATH", os.path.join(HERE, "catalog.csv"))
AVAIL_PATH = os.getenv("AVAIL_PATH", os.path.join(HERE, "availability.csv"))
LOAN_DAYS = int(os.getenv("LOAN_DAYS", "14"))
MAX_LOANS = int(os.getenv("MAX_LOANS", "5"))
SEED_DEMO_LOANS = os.getenv("SEED_DEMO_LOANS", "1") == "1"


def now():
    return datetime.now(timezone.utc)


def iso(dt):
    return dt.isoformat(timespec="seconds")


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  email TEXT NOT NULL UNIQUE,
  password_hash TEXT NOT NULL,
  role TEXT NOT NULL DEFAULT 'student' CHECK (role IN ('student','admin')),
  active INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
  token_hash TEXT PRIMARY KEY,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  expires_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS books (
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  author TEXT NOT NULL DEFAULT '',
  subjects TEXT NOT NULL DEFAULT '',
  description TEXT NOT NULL DEFAULT '',
  audience TEXT NOT NULL DEFAULT '',
  series TEXT NOT NULL DEFAULT '',
  isbn TEXT NOT NULL DEFAULT '',
  base_checkouts INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS copies (
  book_id TEXT NOT NULL REFERENCES books(id) ON DELETE CASCADE,
  branch TEXT NOT NULL,
  total INTEGER NOT NULL DEFAULT 1 CHECK (total >= 0),
  PRIMARY KEY (book_id, branch)
);
CREATE TABLE IF NOT EXISTS loans (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users(id),
  book_id TEXT NOT NULL REFERENCES books(id) ON DELETE CASCADE,
  branch TEXT NOT NULL,
  issued_at TEXT NOT NULL,
  due_at TEXT NOT NULL,
  returned_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_loans_user ON loans(user_id);
CREATE INDEX IF NOT EXISTS idx_loans_open ON loans(book_id, branch) WHERE returned_at IS NULL;
CREATE TABLE IF NOT EXISTS holds (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users(id),
  book_id TEXT NOT NULL REFERENCES books(id) ON DELETE CASCADE,
  created_at TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','fulfilled','cancelled'))
);
CREATE INDEX IF NOT EXISTS idx_holds_book ON holds(book_id, status);
"""


def connect():
    conn = sqlite3.connect(DB_PATH, timeout=10, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


@contextmanager
def session():
    conn = connect()
    try:
        yield conn
    finally:
        conn.close()


def get_db():
    """FastAPI dependency: one connection per request."""
    with session() as conn:
        yield conn


def _int(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return 0


def _demo_user(conn):
    row = conn.execute("SELECT id FROM users WHERE email='demo.reader@library.local'").fetchone()
    if row:
        return row["id"]
    cur = conn.execute(
        "INSERT INTO users(name,email,password_hash,role,created_at) VALUES(?,?,?,?,?)",
        ("Demo Reader", "demo.reader@library.local",
         security.hash_password(secrets.token_urlsafe(24)), "student", iso(now())))
    return cur.lastrowid


def _seed_books(conn):
    """First run only: import catalog.csv (+ availability.csv) into the database."""
    if conn.execute("SELECT COUNT(*) FROM books").fetchone()[0] > 0 or not os.path.exists(CATALOG_PATH):
        return
    with open(CATALOG_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ids = set()
    for r in rows:
        bid = str(r["id"]).strip()
        ids.add(bid)
        conn.execute(
            "INSERT OR IGNORE INTO books(id,title,author,subjects,description,audience,series,isbn,base_checkouts)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (bid, r.get("title", ""), r.get("author", ""), r.get("subjects", ""),
             r.get("description", ""), (r.get("audience", "") or "").lower().strip(),
             r.get("series", ""), r.get("isbn", ""), _int(r.get("checkouts"))))

    shelf = []  # (book_id, branch, copies currently on the shelf)
    if os.path.exists(AVAIL_PATH):
        with open(AVAIL_PATH, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                shelf.append((str(r["id"]).strip(), str(r["branch"]).upper().strip(), _int(r["copies"])))
    else:
        shelf = [(str(r["id"]).strip(), "MAIN", _int(r.get("available"))) for r in rows]
    covered = {b for b, _, _ in shelf}
    shelf += [(b, "MAIN", 1) for b in ids - covered]  # every book owns at least one copy

    rng = random.Random(7)
    demo_id = None
    for bid, branch, on_shelf in shelf:
        if bid not in ids:
            continue
        # Branches showing 0 copies in the CSV are modelled as "1 copy, currently on loan"
        conn.execute("INSERT OR REPLACE INTO copies(book_id,branch,total) VALUES(?,?,?)",
                     (bid, branch, max(on_shelf, 1)))
        if on_shelf == 0 and SEED_DEMO_LOANS:
            demo_id = demo_id or _demo_user(conn)
            due = now() + timedelta(days=rng.randint(-6, 12))   # some overdue, for the demo
            conn.execute(
                "INSERT INTO loans(user_id,book_id,branch,issued_at,due_at) VALUES(?,?,?,?,?)",
                (demo_id, bid, branch, iso(due - timedelta(days=LOAN_DAYS)), iso(due)))


def _ensure_admin(conn):
    if conn.execute("SELECT 1 FROM users WHERE role='admin'").fetchone():
        return
    email = os.getenv("ADMIN_EMAIL", "admin@library.local").lower()
    password = os.getenv("ADMIN_PASSWORD")
    generated = password is None
    password = password or secrets.token_urlsafe(9)
    conn.execute("INSERT INTO users(name,email,password_hash,role,created_at) VALUES(?,?,?,?,?)",
                 ("Librarian", email, security.hash_password(password), "admin", iso(now())))
    if generated:
        print(f"\n=== Admin account created ===\n  email:    {email}\n  password: {password}\n"
              "  (shown once; set ADMIN_PASSWORD to choose your own)\n")


def init():
    with session() as conn:
        conn.executescript(SCHEMA)
        _seed_books(conn)
        _ensure_admin(conn)
        conn.commit()


# ---------- shared queries ----------
def availability(conn, book_id=None):
    """{(book_id, branch): copies available now}"""
    sql = ("SELECT c.book_id, c.branch, c.total - COUNT(l.id) AS available FROM copies c "
           "LEFT JOIN loans l ON l.book_id=c.book_id AND l.branch=c.branch AND l.returned_at IS NULL")
    args = ()
    if book_id is not None:
        sql += " WHERE c.book_id=?"
        args = (book_id,)
    sql += " GROUP BY c.book_id, c.branch"
    return {(r["book_id"], r["branch"]): max(r["available"], 0) for r in conn.execute(sql, args)}


def checkout_counts(conn):
    """{book_id: lifetime checkouts} = imported history + loans made here."""
    return {r["id"]: r["n"] for r in conn.execute(
        "SELECT b.id, b.base_checkouts + COUNT(l.id) AS n FROM books b "
        "LEFT JOIN loans l ON l.book_id=b.id GROUP BY b.id")}


def load_books_df():
    import pandas as pd
    with session() as conn:
        df = pd.read_sql_query(
            "SELECT id,title,author,subjects,description,audience,series FROM books ORDER BY id", conn)
    return df.fillna("")
