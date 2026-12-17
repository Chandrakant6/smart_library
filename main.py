"""Smart Library Recommender — single-file API (auth is in auth.py)."""
import hashlib, os, secrets, threading
from datetime import timedelta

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
model = TextEmbedding(MODEL_NAME)
_index_lock = threading.Lock()
_vec_cache = {}
_emb_dim = None
books = None
ids = []
id_to_idx = {}
subject_sets = []
emb = None


def _rebuild_index(allow_empty=False):
    global books, ids, id_to_idx, subject_sets, emb, _emb_dim
    df = db.load_books_df()
    with _index_lock:
        if df.empty:
            if not allow_empty:
                raise SystemExit("No books in the database. Put catalog.sql (or catalog.csv) next to main.py and delete library.db.")
            books = df
            ids = []
            id_to_idx = {}
            subject_sets = []
            emb = np.empty((0, _emb_dim or 384), dtype="float32")
            return

        texts = (df["title"].astype(str) + ". "
                 + df["subjects"].astype(str).str.replace(";", ", ") + ". "
                 + df["description"].astype(str)).tolist()
        cache_key = hashlib.sha1("\n".join(texts).encode("utf-8")).hexdigest()

        if not _vec_cache and os.path.exists(CACHE_PATH):
            cached = np.load(CACHE_PATH, allow_pickle=False)
            if str(cached["key"]) == cache_key and len(cached["emb"]) == len(texts):
                for t, vec in zip(texts, cached["emb"]):
                    _vec_cache[t] = vec

        missing = [t for t in dict.fromkeys(texts) if t not in _vec_cache]
        if missing:
            v = np.array(list(model.embed(missing)), dtype="float32")
            norms = np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
            v = v / norms
            for t, vec in zip(missing, v):
                _vec_cache[t] = vec

        new_emb = np.stack([_vec_cache[t] for t in texts]).astype("float32", copy=False)
        _emb_dim = int(new_emb.shape[1])
        if missing or not os.path.exists(CACHE_PATH):
            np.savez(CACHE_PATH, emb=new_emb, key=np.array(cache_key))

        new_ids = df["id"].tolist()
        books = df
        ids = new_ids
        id_to_idx = {bid: i for i, bid in enumerate(new_ids)}
        subject_sets = [{s.strip().lower() for s in str(x).split(";") if s.strip()} for x in df["subjects"]]
        emb = new_emb


def _catalog_ref():
    with _index_lock:
        return books, ids, id_to_idx, subject_sets, emb


_rebuild_index(allow_empty=False)


def _snapshot(cat_ids=None):
    if cat_ids is None:
        cat_ids = _catalog_ref()[1]
    with db.session() as conn:
        avail = db.available(conn)
        counts = db.checkout_counts(conn)
    pop = np.log1p(np.array([counts.get(b, 0) for b in cat_ids], dtype=float))
    if len(pop) and pop.max() > 0:
        pop = pop / pop.max()
    return {"avail": avail, "pop": pop}


def _jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def _build_results(scores, exclude_idx, audience, k, snap,
                   source_subjects=None, source_series=None, available_only=False,
                   cat_books=None, cat_ids=None, cat_subjects=None):
    if cat_books is None:
        cat_books, cat_ids, _, cat_subjects, _ = _catalog_ref()
    rows = []
    for raw_i in np.argsort(-scores):
        i = int(raw_i)
        if i == exclude_idx:
            continue
        if audience and cat_books.at[i, "audience"] and cat_books.at[i, "audience"] != audience:
            continue
        if source_series and cat_books.at[i, "series"] == source_series:
            continue
        copies = snap["avail"].get(cat_ids[i], 0)
        if available_only and copies <= 0:
            continue
        shared = (source_subjects or set()) & cat_subjects[i]
        subj = _jaccard(source_subjects or set(), cat_subjects[i])
        final = (W_EMB * float(scores[i]) + W_SUBJ * subj
                 + W_POP * float(snap["pop"][i]) + (AVAILABLE_BONUS if copies > 0 else 0.0))
        rows.append((final, i, copies, shared))

    rows.sort(key=lambda r: -r[0])
    out = []
    for final, i, copies, shared in rows:
        out.append({
            "id": cat_ids[i], "title": cat_books.at[i, "title"], "author": cat_books.at[i, "author"],
            "audience": cat_books.at[i, "audience"], "copies_available": copies,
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
    cat_books, _, _, _, _ = _catalog_ref()
    return {"ok": True, "books": len(cat_books)}


@app.get("/books")
def browse(limit: int = Query(24, ge=1, le=100), offset: int = Query(0, ge=0),
           audience: str = "", available_only: bool = False):
    cat_books, cat_ids, _, _, _ = _catalog_ref()
    snap = _snapshot(cat_ids)
    out = []
    for i in range(len(cat_books)):
        if audience and cat_books.at[i, "audience"] != audience.lower():
            continue
        copies = snap["avail"].get(cat_ids[i], 0)
        if available_only and copies <= 0:
            continue
        out.append({"id": cat_ids[i], "title": cat_books.at[i, "title"], "author": cat_books.at[i, "author"],
                    "audience": cat_books.at[i, "audience"], "copies_available": copies,
                    "status": "Available now" if copies > 0 else "Checked out - place a hold",
                    "why": ""})
    return out[offset: offset + limit]


@app.get("/books/{book_id}")
def book_details(book_id: str, conn=Depends(db.get_db)):
    b = conn.execute("SELECT id,title,author,subjects,description,audience,series,isbn,copies "
                     "FROM books WHERE id=?", (book_id,)).fetchone()
    if not b:
        raise HTTPException(404, "Unknown book.")
    out = dict(b)
    out["subjects"] = [s.strip() for s in b["subjects"].split(";") if s.strip()]
    out["copies_available"] = db.available(conn, book_id)
    out["holds"] = conn.execute(
        "SELECT COUNT(*) FROM holds WHERE book_id=? AND status='pending'", (book_id,)).fetchone()[0]
    return out


@app.get("/similar/{book_id}")
def similar(book_id: str, k: int = Query(10, ge=1, le=50),
            audience: str = "", available_only: bool = False):
    cat_books, cat_ids, cat_idx, cat_subj, cat_emb = _catalog_ref()
    if book_id not in cat_idx:
        raise HTTPException(404, "Unknown book id")
    i = cat_idx[book_id]
    aud = (audience or cat_books.at[i, "audience"]).lower()
    return _build_results(cat_emb @ cat_emb[i], i, aud, k, _snapshot(cat_ids),
                          source_subjects=cat_subj[i],
                          source_series=cat_books.at[i, "series"] or None,
                          available_only=available_only,
                          cat_books=cat_books, cat_ids=cat_ids, cat_subjects=cat_subj)


@app.get("/search")
def search(q: str, k: int = Query(10, ge=1, le=50),
           audience: str = "", available_only: bool = False):
    cat_books, cat_ids, _, cat_subj, cat_emb = _catalog_ref()
    if not len(cat_ids):
        return []
    v = np.array(list(model.embed([q])), dtype="float32")[0]
    v = v / max(float(np.linalg.norm(v)), 1e-12)
    return _build_results(cat_emb @ v, -1, audience.lower(), k, _snapshot(cat_ids),
                          available_only=available_only,
                          cat_books=cat_books, cat_ids=cat_ids, cat_subjects=cat_subj)


# ---------- Circulation ----------
class LoanIn(BaseModel):
    book_id: str = Field(max_length=100)


class HoldIn(BaseModel):
    book_id: str = Field(max_length=100)


LOAN_SQL = (
    "SELECT l.id, l.book_id, b.title, b.author, l.issued_at, l.due_at, l.returned_at, "
    "u.name AS user_name, u.email AS user_email FROM loans l "
    "JOIN books b ON b.id=l.book_id JOIN users u ON u.id=l.user_id"
)


def _loan_json(r, admin=False):
    now = db.now()
    overdue = r["returned_at"] is None and db.ts(r["due_at"]) < now
    out = {"id": r["id"], "book_id": r["book_id"], "title": r["title"], "author": r["author"],
           "issued_at": r["issued_at"], "due_at": r["due_at"],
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
        if avail <= 0:
            raise HTTPException(409, "All copies are on loan. Place a hold instead.")
        if _queue_ahead(_pending_holds(conn, body.book_id), user["id"]) >= avail:
            raise HTTPException(409, "The available copies are reserved for patrons in the hold queue.")
        # Single timestamp for both issued_at and due_at so they're always consistent.
        issued = db.now()
        due = issued + timedelta(days=db.LOAN_DAYS)
        cur = conn.execute("INSERT INTO loans(user_id,book_id,issued_at,due_at) VALUES(?,?,?,?)",
                           (user["id"], body.book_id, db.iso(issued), db.iso(due)))
        conn.execute("UPDATE holds SET status='fulfilled' WHERE book_id=? AND user_id=? AND status='pending'",
                     (body.book_id, user["id"]))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return {"loan_id": cur.lastrowid, "due_at": db.iso(due),
            "message": f"Borrowed. Due {due.strftime('%d %b %Y')}."}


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
        if db.available(conn, body.book_id) > len(holds):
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
        ready = position <= db.available(conn, h["book_id"])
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


# ---------- Admin panel ----------
class BookIn(BaseModel):
    id: str = Field(default="", max_length=100)
    title: str = Field(min_length=1, max_length=300)
    author: str = Field(default="", max_length=200)
    subjects: str = Field(default="", max_length=500)
    description: str = Field(default="", max_length=4000)
    audience: str = Field(default="adult", pattern="^(children|teen|adult)$")
    series: str = Field(default="", max_length=200)
    isbn: str = Field(default="", max_length=40)
    copies: int = Field(default=1, ge=0, le=1000)


class UserActiveIn(BaseModel):
    active: bool


def _next_book_id(conn) -> str:
    rows = conn.execute("SELECT id FROM books").fetchall()
    nums = [int(r["id"]) for r in rows if r["id"].isdigit()]
    candidate = str(max(nums) + 1) if nums else "1"
    while conn.execute("SELECT 1 FROM books WHERE id=?", (candidate,)).fetchone():
        candidate = "b-" + secrets.token_hex(4)
    return candidate


def _admin_book_row(conn, book_id: str):
    b = conn.execute("SELECT id,title,author,subjects,description,audience,series,isbn,copies "
                     "FROM books WHERE id=?", (book_id,)).fetchone()
    if not b:
        return None
    out = dict(b)
    out["copies_available"] = db.available(conn, book_id)
    out["active_loans"] = conn.execute(
        "SELECT COUNT(*) FROM loans WHERE book_id=? AND returned_at IS NULL", (book_id,)).fetchone()[0]
    out["pending_holds"] = conn.execute(
        "SELECT COUNT(*) FROM holds WHERE book_id=? AND status='pending'", (book_id,)).fetchone()[0]
    return out


@app.get("/admin/summary")
def admin_summary(_=Depends(auth.require_admin), conn=Depends(db.get_db)):
    now_iso = db.iso(db.now())
    avail = db.available(conn)
    popular = []
    for r in conn.execute(
            "SELECT b.id, b.title, b.author, b.base_checkouts + COUNT(l.id) AS checkouts, "
            "SUM(CASE WHEN l.id IS NOT NULL AND l.returned_at IS NULL THEN 1 ELSE 0 END) AS active_loans "
            "FROM books b LEFT JOIN loans l ON l.book_id=b.id "
            "GROUP BY b.id ORDER BY checkouts DESC, b.title LIMIT 10"):
        popular.append({
            "id": r["id"], "title": r["title"], "author": r["author"],
            "checkouts": r["checkouts"], "active_loans": r["active_loans"] or 0,
            "available": avail.get(r["id"], 0),
        })
    return {
        "books": conn.execute("SELECT COUNT(*) FROM books").fetchone()[0],
        "copies": conn.execute("SELECT COALESCE(SUM(copies), 0) FROM books").fetchone()[0],
        "active_loans": conn.execute("SELECT COUNT(*) FROM loans WHERE returned_at IS NULL").fetchone()[0],
        "overdue_loans": conn.execute(
            "SELECT COUNT(*) FROM loans WHERE returned_at IS NULL AND due_at < ?", (now_iso,)).fetchone()[0],
        "pending_holds": conn.execute("SELECT COUNT(*) FROM holds WHERE status='pending'").fetchone()[0],
        "students": conn.execute("SELECT COUNT(*) FROM users WHERE role='student'").fetchone()[0],
        "active_students": conn.execute(
            "SELECT COUNT(*) FROM users WHERE role='student' AND active=1").fetchone()[0],
        "popular_books": popular,
    }


@app.get("/admin/books")
def admin_books(q: str = "", _=Depends(auth.require_admin), conn=Depends(db.get_db)):
    avail = db.available(conn)
    loans_map = {r["book_id"]: r["n"] for r in conn.execute(
        "SELECT book_id, COUNT(*) AS n FROM loans WHERE returned_at IS NULL GROUP BY book_id")}
    holds_map = {r["book_id"]: r["n"] for r in conn.execute(
        "SELECT book_id, COUNT(*) AS n FROM holds WHERE status='pending' GROUP BY book_id")}
    needle = q.strip().lower()
    out = []
    for b in conn.execute(
            "SELECT id,title,author,subjects,description,audience,series,isbn,copies FROM books ORDER BY title"):
        if needle and not any(needle in (b[f] or "").lower()
                              for f in ("id", "title", "author", "subjects", "isbn")):
            continue
        bid = b["id"]
        item = dict(b)
        item["copies_available"] = avail.get(bid, 0)
        item["active_loans"] = loans_map.get(bid, 0)
        item["pending_holds"] = holds_map.get(bid, 0)
        out.append(item)
    return out


@app.post("/admin/books", status_code=201)
def admin_create_book(body: BookIn, _=Depends(auth.require_admin), conn=Depends(db.get_db)):
    title = body.title.strip()
    if not title:
        raise HTTPException(422, "Title is required.")
    conn.execute("BEGIN IMMEDIATE")
    try:
        book_id = body.id.strip() or _next_book_id(conn)
        if conn.execute("SELECT 1 FROM books WHERE id=?", (book_id,)).fetchone():
            raise HTTPException(409, f"Book id '{book_id}' already exists.")
        conn.execute(
            "INSERT INTO books(id,title,author,subjects,description,audience,series,isbn,copies) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (book_id, title, body.author.strip(), body.subjects.strip(),
             body.description.strip(), body.audience, body.series.strip(), body.isbn.strip(), body.copies))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    _rebuild_index(allow_empty=True)
    return _admin_book_row(conn, book_id)


@app.put("/admin/books/{book_id}")
def admin_update_book(book_id: str, body: BookIn, _=Depends(auth.require_admin), conn=Depends(db.get_db)):
    title = body.title.strip()
    if not title:
        raise HTTPException(422, "Title is required.")
    conn.execute("BEGIN IMMEDIATE")
    try:
        _book_exists(conn, book_id)
        active_n = conn.execute(
            "SELECT COUNT(*) FROM loans WHERE book_id=? AND returned_at IS NULL", (book_id,)).fetchone()[0]
        if body.copies < active_n:
            raise HTTPException(409, f"Cannot set copies below {active_n} active loan(s).")
        conn.execute(
            "UPDATE books SET title=?, author=?, subjects=?, description=?, audience=?, series=?, isbn=?, copies=? "
            "WHERE id=?",
            (title, body.author.strip(), body.subjects.strip(), body.description.strip(),
             body.audience, body.series.strip(), body.isbn.strip(), body.copies, book_id))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    _rebuild_index(allow_empty=True)
    return _admin_book_row(conn, book_id)


@app.delete("/admin/books/{book_id}")
def admin_delete_book(book_id: str, _=Depends(auth.require_admin), conn=Depends(db.get_db)):
    conn.execute("BEGIN IMMEDIATE")
    try:
        _book_exists(conn, book_id)
        if conn.execute("SELECT 1 FROM loans WHERE book_id=? AND returned_at IS NULL",
                        (book_id,)).fetchone():
            raise HTTPException(409, "Cannot delete a book with active loans.")
        conn.execute("DELETE FROM books WHERE id=?", (book_id,))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    _rebuild_index(allow_empty=True)
    return {"ok": True}


@app.get("/admin/users")
def admin_users(_=Depends(auth.require_admin), conn=Depends(db.get_db)):
    rows = conn.execute(
        "SELECT u.id, u.name, u.email, u.role, u.active, u.created_at, "
        "(SELECT COUNT(*) FROM loans l WHERE l.user_id=u.id AND l.returned_at IS NULL) AS active_loans, "
        "(SELECT COUNT(*) FROM loans l WHERE l.user_id=u.id) AS total_loans, "
        "(SELECT COUNT(*) FROM holds h WHERE h.user_id=u.id AND h.status='pending') AS pending_holds "
        "FROM users u ORDER BY u.role DESC, u.id DESC"
    ).fetchall()
    return [{
        "id": r["id"], "name": r["name"], "email": r["email"], "role": r["role"],
        "active": bool(r["active"]), "created_at": r["created_at"],
        "active_loans": r["active_loans"], "total_loans": r["total_loans"],
        "pending_holds": r["pending_holds"],
    } for r in rows]


@app.patch("/admin/users/{user_id}")
def admin_toggle_user(user_id: int, body: UserActiveIn,
                      admin=Depends(auth.require_admin), conn=Depends(db.get_db)):
    if user_id == admin["id"]:
        raise HTTPException(400, "Cannot change status of your own account.")
    row = conn.execute("SELECT id, role FROM users WHERE id=?", (user_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Unknown user.")
    if row["role"] == "admin":
        raise HTTPException(403, "Cannot modify an admin account.")
    conn.execute("UPDATE users SET active=? WHERE id=?", (1 if body.active else 0, user_id))
    if not body.active:
        conn.execute("DELETE FROM sessions WHERE user_id=?", (user_id,))
    conn.commit()
    return {"ok": True, "active": body.active}
