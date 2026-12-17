"""SQLite schema, seeding, and shared queries."""
import csv, os, random, secrets, sqlite3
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
  isbn TEXT NOT NULL DEFAULT '', base_checkouts INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS copies (
  book_id TEXT NOT NULL REFERENCES books(id) ON DELETE CASCADE,
  branch TEXT NOT NULL, total INTEGER NOT NULL DEFAULT 1 CHECK (total >= 0),
  PRIMARY KEY (book_id, branch)
);
CREATE TABLE IF NOT EXISTS loans (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users(id),
  book_id TEXT NOT NULL REFERENCES books(id) ON DELETE CASCADE,
  branch TEXT NOT NULL, issued_at TEXT NOT NULL, due_at TEXT NOT NULL,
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
    if conn.execute("SELECT COUNT(*) FROM books").fetchone()[0] > 0 or not os.path.exists(CATALOG_PATH):
        return
    with open(CATALOG_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        # MARC exports can leave audience blank; treat unknown as adult so it
        # never leaks into children's/teen searches.
        aud = (r.get("audience", "") or "").lower().strip() or "adult"
        conn.execute(
            "INSERT OR IGNORE INTO books(id,title,author,subjects,description,audience,series,isbn,base_checkouts)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (r["id"].strip(), r.get("title", ""), r.get("author", ""), r.get("subjects", ""),
             r.get("description", ""), aud, r.get("series", ""), r.get("isbn", ""),
             _int(r.get("checkouts"))))

    # Availability: explicit CSV rows, else 1 copy at MAIN per book.
    # A row in availability.csv with copies=0 means "1 copy, currently on loan"
    # (that's how the demo seeds overdue loans). A catalog row with NO
    # availability entry and NO `available` column means 1 copy on shelf.
    avail = {}
    if os.path.exists(AVAIL_PATH):
        with open(AVAIL_PATH, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                avail[(r["id"].strip(), r["branch"].upper().strip())] = _int(r["copies"])
    else:
        for r in rows:
            bid = r["id"].strip()
            # MARC output has an `available` column but writes 0 for everything;
            # only trust it if the catalog actually carries availability data.
            if "available" in r and r["available"] != "":
                avail[(bid, "MAIN")] = _int(r["available"])
            else:
                avail[(bid, "MAIN")] = 1
    for r in rows:
        avail.setdefault((r["id"].strip(), "MAIN"), 1)

    rng = random.Random(7)
    demo_id = None
    for (bid, branch), on_shelf in avail.items():
        conn.execute("INSERT OR REPLACE INTO copies(book_id,branch,total) VALUES(?,?,?)",
                     (bid, branch, max(on_shelf, 1)))
        # Only seed a demo loan when the CSV explicitly says 0 (i.e. the data
        # author meant "this copy is out"), never for MARC's blanket 0s.
        if on_shelf == 0 and SEED_DEMO_LOANS and os.path.exists(AVAIL_PATH):
            demo_id = demo_id or _demo_user(conn)
            due = now() + timedelta(days=rng.randint(-6, 12))
            conn.execute("INSERT INTO loans(user_id,book_id,branch,issued_at,due_at) VALUES(?,?,?,?,?)",
                         (demo_id, bid, branch, iso(due - timedelta(days=LOAN_DAYS)), iso(due)))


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
def available(conn, book_id=None, branch=None):
    """Copies available now. int if book_id+branch, dict {(id,branch): n} otherwise."""
    sql = ("SELECT c.book_id, c.branch, c.total - COUNT(l.id) AS n FROM copies c "
           "LEFT JOIN loans l ON l.book_id=c.book_id AND l.branch=c.branch AND l.returned_at IS NULL")
    args = []
    if book_id is not None:
        sql += " WHERE c.book_id=?"; args.append(book_id)
    if branch:
        sql += (" AND " if book_id is not None else " WHERE ") + "c.branch=?"; args.append(branch)
    sql += " GROUP BY c.book_id, c.branch"
    rows = list(conn.execute(sql, args))
    if book_id is not None and branch:
        return max(rows[0]["n"], 0) if rows else 0
    return {(r["book_id"], r["branch"]): max(r["n"], 0) for r in rows}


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
