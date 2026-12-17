"""Smart Library Recommender — single-file API (auth is in auth.py)."""
import hashlib, os
from datetime import datetime, timedelta

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastembed import TextEmbedding
from pydantic import BaseModel, Field

import auth, db

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = os.getenv("MODEL_NAME", "BAAI/bge-small-en-v1.5")
CACHE_PATH = os.getenv("CACHE_PATH", os.path.join(
    HERE, "embeddings_" + MODEL_NAME.replace("/", "_") + ".npz"))

W_EMB, W_SUBJ, W_POP = 0.75, 0.20, 0.05
AVAILABLE_BONUS = 0.15

# ---------- Load data ----------
db.init()
books = db.load_books_df()
if books.empty:
    raise SystemExit("No books in the database. Put a catalog.csv next to main.py and delete library.db.")
ids = books["id"].tolist()
id_to_idx = {bid: i for i, bid in enumerate(ids)}
subject_sets = [{s.strip().lower() for s in str(x).split(";") if s.strip()} for x in books["subjects"]]

model = TextEmbedding(MODEL_NAME)
texts = (books["title"].astype(str) + ". "
         + books["subjects"].astype(str).str.replace(";", ", ") + ". "
         + books["description"].astype(str)).tolist()
cache_key = hashlib.sha1("\n".join(texts).encode("utf-8")).hexdigest()

emb = None
if os.path.exists(CACHE_PATH):
    cached = np.load(CACHE_PATH, allow_pickle=False)
    if str(cached["key"]) == cache_key:
        emb = cached["emb"]
if emb is None:
    v = np.array(list(model.embed(texts)), dtype="float32")
    emb = v / np.linalg.norm(v, axis=1, keepdims=True)
    np.savez(CACHE_PATH, emb=emb, key=np.array(cache_key))


def _snapshot():
    with db.session() as conn:
        avail = db.available(conn)
        counts = db.checkout_counts(conn)
    by_book = {}
    for (bid, _), n in avail.items():
        by_book[bid] = by_book.get(bid, 0) + n
    pop = np.log1p(np.array([counts.get(b, 0) for b in ids], dtype=float))
    m = pop.max()
    if m > 0:
        pop = pop / m
    return {"avail": avail, "by_book": by_book, "pop": pop}


def _copies(book_id, branch, snap):
    return snap["avail"].get((book_id, branch), 0) if branch else snap["by_book"].get(book_id, 0)


def _jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def _build_results(scores, exclude_idx, branch, audience, k, snap,
                   source_subjects=None, source_series=None):
    rows = []
    for raw_i in np.argsort(-scores):
        i = int(raw_i)
        if i == exclude_idx:
            continue
        if audience and books.at[i, "audience"] and books.at[i, "audience"] != audience:
            continue
        if source_series and books.at[i, "series"] == source_series:
            continue
        shared = (source_subjects or set()) & subject_sets[i]
        subj = _jaccard(source_subjects or set(), subject_sets[i])
        copies = _copies(ids[i], branch, snap)
        final = (W_EMB * float(scores[i]) + W_SUBJ * subj
                 + W_POP * float(snap["pop"][i]) + (AVAILABLE_BONUS if copies > 0 else 0.0))
        rows.append((final, i, copies, shared))

    rows.sort(key=lambda r: -r[0])
    out = []
    for final, i, copies, shared in rows:
        out.append({
            "id": ids[i], "title": books.at[i, "title"], "author": books.at[i, "author"],
            "audience": books.at[i, "audience"], "copies_available": copies,
            "status": "Available now" if copies > 0 else "Checked out - place a hold",
            "why": ("Shares subjects: " + ", ".join(sorted(shared)[:3])) if shared
                   else "Similar themes and tone",
            "score": round(final, 4),
        })
        if len(out) >= k:
            break
    return out


# ---------- App ----------
app = FastAPI(title="Library Recommender")
app.add_middleware(CORSMiddleware,
                   allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
                   allow_methods=["*"], allow_headers=["Authorization", "Content-Type"])
app.include_router(auth.router)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(os.path.join(HERE, "index.html"))


@app.get("/health")
def health():
    return {"ok": True, "books": len(books)}


@app.get("/branches")
def branches(conn=Depends(db.get_db)):
    return [r["branch"] for r in conn.execute("SELECT DISTINCT branch FROM copies ORDER BY branch")]


@app.get("/books")
def browse(limit: int = Query(24, ge=1, le=100), offset: int = Query(0, ge=0),
           branch: str = "", audience: str = "", available_only: bool = False):
    snap, branch = _snapshot(), branch.upper().strip()
    out = []
    for i in range(len(books)):
        if audience and books.at[i, "audience"] != audience.lower():
            continue
        copies = _copies(ids[i], branch, snap)
        if available_only and copies <= 0:
            continue
        out.append({"id": ids[i], "title": books.at[i, "title"], "author": books.at[i, "author"],
                    "audience": books.at[i, "audience"], "copies_available": copies,
                    "status": "Available now" if copies > 0 else "Checked out - place a hold",
                    "why": ""})
    return out[offset: offset + limit]


@app.get("/books/{book_id}")
def book_details(book_id: str, conn=Depends(db.get_db)):
    b = conn.execute("SELECT id,title,author,subjects,description,audience,series,isbn "
                     "FROM books WHERE id=?", (book_id,)).fetchone()
    if not b:
        raise HTTPException(404, "Unknown book.")
    avail = db.available(conn, book_id)
    totals = {r["branch"]: r["total"] for r in
              conn.execute("SELECT branch,total FROM copies WHERE book_id=?", (book_id,))}
    out = dict(b)
    out["subjects"] = [s.strip() for s in b["subjects"].split(";") if s.strip()]
    out["branches"] = [{"branch": br, "total": totals[br], "available": avail.get((book_id, br), 0)}
                       for br in sorted(totals)]
    out["holds"] = conn.execute(
        "SELECT COUNT(*) FROM holds WHERE book_id=? AND status='pending'", (book_id,)).fetchone()[0]
    return out


@app.get("/similar/{book_id}")
def similar(book_id: str, k: int = Query(10, ge=1, le=50), branch: str = "",
            audience: str = "", available_only: bool = False):
    if book_id not in id_to_idx:
        raise HTTPException(404, "Unknown book id")
    i = id_to_idx[book_id]
    aud = (audience or books.at[i, "audience"]).lower()
    results = _build_results(emb @ emb[i], i, branch.upper().strip(), aud, k, _snapshot(),
                             source_subjects=subject_sets[i],
                             source_series=books.at[i, "series"] or None)
    return [r for r in results if not available_only or r["copies_available"] > 0]


@app.get("/search")
def search(q: str, k: int = Query(10, ge=1, le=50), branch: str = "",
           audience: str = "", available_only: bool = False):
    v = np.array(list(model.embed([q])), dtype="float32")[0]
    v = v / np.linalg.norm(v)
    results = _build_results(emb @ v, -1, branch.upper().strip(), audience.lower(), k, _snapshot())
    return [r for r in results if not available_only or r["copies_available"] > 0]


# ---------- Circulation ----------
class LoanIn(BaseModel):
    book_id: str = Field(max_length=100)
    branch: str = Field(default="", max_length=50)


class HoldIn(BaseModel):
    book_id: str = Field(max_length=100)


LOAN_SQL = (
    "SELECT l.id, l.book_id, b.title, b.author, l.branch, l.issued_at, l.due_at, l.returned_at, "
    "u.name AS user_name, u.email AS user_email FROM loans l "
    "JOIN books b ON b.id=l.book_id JOIN users u ON u.id=l.user_id"
)


def _loan_json(r, admin=False):
    now = db.now()
    overdue = r["returned_at"] is None and db.ts(r["due_at"]) < now
    out = {"id": r["id"], "book_id": r["book_id"], "title": r["title"], "author": r["author"],
           "branch": r["branch"], "issued_at": r["issued_at"], "due_at": r["due_at"],
           "returned_at": r["returned_at"], "overdue": overdue,
           "days_overdue": (now - db.ts(r["due_at"])).days if overdue else 0}
    if admin:
        out["user_name"], out["user_email"] = r["user_name"], r["user_email"]
    return out


def _pending_holds(conn, book_id):
    return conn.execute("SELECT id, user_id FROM holds WHERE book_id=? AND status='pending' ORDER BY id",
                        (book_id,)).fetchall()


def _queue_ahead(holds, user_id):
    for n, h in enumerate(holds):
        if h["user_id"] == user_id:
            return n
    return len(holds)


def _book_exists(conn, book_id):
    if not conn.execute("SELECT 1 FROM books WHERE id=?", (book_id,)).fetchone():
        raise HTTPException(404, "Unknown book.")


@app.post("/loans", status_code=201)
def issue_loan(body: LoanIn, user=Depends(auth.current_user), conn=Depends(db.get_db)):
    branch = body.branch.upper().strip()
    conn.execute("BEGIN IMMEDIATE")
    try:
        _book_exists(conn, body.book_id)
        if conn.execute("SELECT COUNT(*) FROM loans WHERE user_id=? AND returned_at IS NULL",
                        (user["id"],)).fetchone()[0] >= db.MAX_LOANS:
            raise HTTPException(409, f"Loan limit reached ({db.MAX_LOANS} books). Return one first.")
        if conn.execute("SELECT 1 FROM loans WHERE user_id=? AND book_id=? AND returned_at IS NULL",
                        (user["id"], body.book_id)).fetchone():
            raise HTTPException(409, "You already have this book on loan.")
        avail = db.available(conn, body.book_id)
        total_avail = sum(avail.values())
        if total_avail == 0:
            raise HTTPException(409, "All copies are on loan. Place a hold instead.")
        if branch:
            if avail.get((body.book_id, branch), 0) <= 0:
                raise HTTPException(409, f"No copy available at {branch}. Try another branch.")
        else:
            branch = sorted(b for (_, b), n in avail.items() if n > 0)[0]
        if _queue_ahead(_pending_holds(conn, body.book_id), user["id"]) >= total_avail:
            raise HTTPException(409, "The available copies are reserved for patrons in the hold queue.")
        # Single timestamp for both issued_at and due_at so they're always consistent.
        issued = db.now()
        due = issued + timedelta(days=db.LOAN_DAYS)
        cur = conn.execute("INSERT INTO loans(user_id,book_id,branch,issued_at,due_at) VALUES(?,?,?,?,?)",
                           (user["id"], body.book_id, branch, db.iso(issued), db.iso(due)))
        conn.execute("UPDATE holds SET status='fulfilled' WHERE book_id=? AND user_id=? AND status='pending'",
                     (body.book_id, user["id"]))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return {"loan_id": cur.lastrowid, "branch": branch, "due_at": db.iso(due),
            "message": f"Borrowed from {branch}. Due {due.strftime('%d %b %Y')}."}


@app.post("/loans/{loan_id}/return")
def return_loan(loan_id: int, user=Depends(auth.current_user), conn=Depends(db.get_db)):
    row = conn.execute("SELECT * FROM loans WHERE id=?", (loan_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Unknown loan.")
    if row["user_id"] != user["id"] and user["role"] != "admin":
        raise HTTPException(403, "That isn't your loan.")
    returned = db.now()
    cur = conn.execute("UPDATE loans SET returned_at=? WHERE id=? AND returned_at IS NULL",
                       (db.iso(returned), loan_id))
    conn.commit()
    if cur.rowcount == 0:
        raise HTTPException(409, "Already returned.")
    return {"ok": True, "returned_at": db.iso(returned),
            "was_overdue": db.ts(row["due_at"]) < returned}


@app.get("/loans/me")
def my_loans(status: str = Query("active", pattern="^(active|history|all)$"),
             user=Depends(auth.current_user), conn=Depends(db.get_db)):
    sql = LOAN_SQL + " WHERE l.user_id=?"
    if status == "active":
        sql += " AND l.returned_at IS NULL ORDER BY l.due_at"
    elif status == "history":
        sql += " AND l.returned_at IS NOT NULL ORDER BY l.returned_at DESC LIMIT 50"
    else:
        sql += " ORDER BY l.issued_at DESC"
    return [_loan_json(r) for r in conn.execute(sql, (user["id"],))]


@app.post("/holds", status_code=201)
def place_hold(body: HoldIn, user=Depends(auth.current_user), conn=Depends(db.get_db)):
    conn.execute("BEGIN IMMEDIATE")
    try:
        _book_exists(conn, body.book_id)
        if conn.execute("SELECT 1 FROM loans WHERE user_id=? AND book_id=? AND returned_at IS NULL",
                        (user["id"], body.book_id)).fetchone():
            raise HTTPException(409, "You already have this book on loan.")
        if conn.execute("SELECT 1 FROM holds WHERE user_id=? AND book_id=? AND status='pending'",
                        (user["id"], body.book_id)).fetchone():
            raise HTTPException(409, "You already have a hold on this book.")
        holds = _pending_holds(conn, body.book_id)
        if sum(db.available(conn, body.book_id).values()) > len(holds):
            raise HTTPException(409, "A copy is available now. Borrow it instead.")
        conn.execute("INSERT INTO holds(user_id,book_id,created_at) VALUES(?,?,?)",
                     (user["id"], body.book_id, db.iso(db.now())))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    position = len(holds) + 1
    return {"position": position, "message": f"Hold placed. You are number {position} in the queue."}


@app.get("/holds/me")
def my_holds(user=Depends(auth.current_user), conn=Depends(db.get_db)):
    out = []
    for h in conn.execute(
            "SELECT h.id, h.book_id, b.title, b.author, h.created_at FROM holds h "
            "JOIN books b ON b.id=h.book_id WHERE h.user_id=? AND h.status='pending' ORDER BY h.id",
            (user["id"],)):
        queue = _pending_holds(conn, h["book_id"])
        position = _queue_ahead(queue, user["id"]) + 1
        ready = position <= sum(db.available(conn, h["book_id"]).values())
        out.append({"id": h["id"], "book_id": h["book_id"], "title": h["title"], "author": h["author"],
                    "position": position, "ready": ready, "created_at": h["created_at"]})
    return out


@app.delete("/holds/{hold_id}")
def cancel_hold(hold_id: int, user=Depends(auth.current_user), conn=Depends(db.get_db)):
    cur = conn.execute("UPDATE holds SET status='cancelled' WHERE id=? AND user_id=? AND status='pending'",
                       (hold_id, user["id"]))
    conn.commit()
    if cur.rowcount == 0:
        raise HTTPException(404, "Hold not found.")
    return {"ok": True}


@app.get("/admin/loans")
def admin_loans(status: str = Query("overdue", pattern="^(active|overdue|all)$"),
                _=Depends(auth.require_admin), conn=Depends(db.get_db)):
    sql, args = LOAN_SQL, ()
    if status == "active":
        sql += " WHERE l.returned_at IS NULL"
    elif status == "overdue":
        sql += " WHERE l.returned_at IS NULL AND l.due_at < ?"
        args = (db.iso(db.now()),)
    sql += " ORDER BY l.due_at LIMIT 500"
    return [_loan_json(r, admin=True) for r in conn.execute(sql, args)]
