"""SQLite schema, seeding, and shared queries."""
import csv, os, random, secrets, sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import security

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.getenv("DB_PATH", os.path.join(HERE, "library.db"))
SQL_CATALOG_PATH = os.getenv("SQL_CATALOG_PATH", os.path.join(HERE, "catalog.sql"))
CATALOG_PATH = os.getenv("CATALOG_PATH", os.path.join(HERE, "catalog.csv"))
LOAN_DAYS = int(os.getenv("LOAN_DAYS", "14"))
MAX_LOANS = int(os.getenv("MAX_LOANS", "5"))
SEED_DEMO_LOANS = os.getenv("SEED_DEMO_LOANS", "1") == "1"


def now():
    return datetime.now(timezone.utc)


def iso(dt):
    return dt.isoformat(timespec="seconds")


def ts(s):
    """Parse an ISO timestamp. All timestamps are UTC from iso(); this makes
    comparisons explicit instead of relying on lexicographic string order."""
    return datetime.fromisoformat(s)


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL, email TEXT NOT NULL UNIQUE,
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
  id TEXT PRIMARY KEY, title TEXT NOT NULL, author TEXT NOT NULL DEFAULT '',
  subjects TEXT NOT NULL DEFAULT '', description TEXT NOT NULL DEFAULT '',
  audience TEXT NOT NULL DEFAULT '', series TEXT NOT NULL DEFAULT '',
  isbn TEXT NOT NULL DEFAULT '', base_checkouts INTEGER NOT NULL DEFAULT 0,
  copies INTEGER NOT NULL DEFAULT 1 CHECK (copies >= 0)
);
CREATE TABLE IF NOT EXISTS loans (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users(id),
  book_id TEXT NOT NULL REFERENCES books(id) ON DELETE CASCADE,
  issued_at TEXT NOT NULL, due_at TEXT NOT NULL,
  returned_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_loans_user ON loans(user_id);
CREATE INDEX IF NOT EXISTS idx_loans_open ON loans(book_id) WHERE returned_at IS NULL;
CREATE TABLE IF NOT EXISTS holds (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users(id),
  book_id TEXT NOT NULL REFERENCES books(id) ON DELETE CASCADE,
  created_at TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','fulfilled','cancelled'))
);
CREATE INDEX IF NOT EXISTS idx_holds_book ON holds(book_id, status);
"""


@contextmanager
def session():
    conn = sqlite3.connect(DB_PATH, timeout=10, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
    finally:
        conn.close()


def get_db():
    with session() as conn:
        yield conn


def _int(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return 0


def init():
    with session() as conn:
        conn.executescript(SCHEMA)
        _seed(conn)
        _ensure_admin(conn)
        conn.commit()


def _seed(conn):
    if conn.execute("SELECT COUNT(*) FROM books").fetchone()[0] > 0:
        return
    if os.path.exists(SQL_CATALOG_PATH):
        with open(SQL_CATALOG_PATH, encoding="utf-8") as f:
            conn.executescript(f.read())
        _seed_demo_loans(conn)
        return
    if not os.path.exists(CATALOG_PATH):
        return
    with open(CATALOG_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        aud = (r.get("audience", "") or "").lower().strip() or "adult"
        copies = max(_int(r.get("copies") or r.get("available")), 1)
        conn.execute(
            "INSERT OR IGNORE INTO books(id,title,author,subjects,description,audience,series,isbn,base_checkouts,copies)"
            " VALUES(?,?,?,?,?,?,?,?,?,?)",
            (r["id"].strip(), r.get("title", ""), r.get("author", ""), r.get("subjects", ""),
             r.get("description", ""), aud, r.get("series", ""), r.get("isbn", ""),
             _int(r.get("checkouts")), copies))
    _seed_demo_loans(conn)


def _seed_demo_loans(conn):
    if not SEED_DEMO_LOANS or conn.execute("SELECT COUNT(*) FROM loans").fetchone()[0] > 0:
        return
    rng = random.Random(7)
    demo_id = None
    for r in conn.execute("SELECT id FROM books WHERE copies=1 ORDER BY id").fetchall():
        if rng.random() < 0.25:
            demo_id = demo_id or _demo_user(conn)
            due = now() + timedelta(days=rng.randint(-6, 12))
            conn.execute("INSERT INTO loans(user_id,book_id,issued_at,due_at) VALUES(?,?,?,?)",
                         (demo_id, r["id"], iso(due - timedelta(days=LOAN_DAYS)), iso(due)))


def _demo_user(conn):
    row = conn.execute("SELECT id FROM users WHERE email='demo.reader@library.local'").fetchone()
    if row:
        return row["id"]
    cur = conn.execute(
        "INSERT INTO users(name,email,password_hash,role,created_at) VALUES(?,?,?,?,?)",
        ("Demo Reader", "demo.reader@library.local",
         security.hash_password(secrets.token_urlsafe(24)), "student", iso(now())))
    return cur.lastrowid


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


# ---------- shared queries ----------
def available(conn, book_id=None):
    """Copies available now. int if book_id is given, dict {book_id: n} otherwise."""
    sql = ("SELECT b.id, b.copies - COUNT(l.id) AS n FROM books b "
           "LEFT JOIN loans l ON l.book_id=b.id AND l.returned_at IS NULL")
    args = []
    if book_id is not None:
        sql += " WHERE b.id=?"; args.append(book_id)
    sql += " GROUP BY b.id"
    rows = list(conn.execute(sql, args))
    if book_id is not None:
        return max(rows[0]["n"], 0) if rows else 0
    return {r["id"]: max(r["n"], 0) for r in rows}


def checkout_counts(conn):
    return {r["id"]: r["n"] for r in conn.execute(
        "SELECT b.id, b.base_checkouts + COUNT(l.id) AS n FROM books b "
        "LEFT JOIN loans l ON l.book_id=b.id GROUP BY b.id")}


def load_books_df():
    import pandas as pd
    with session() as conn:
        df = pd.read_sql_query(
            "SELECT id,title,author,subjects,description,audience,series FROM books ORDER BY id", conn)
    return df.fillna("")
