"""Circulation: book details, issue/return, holds, overdue tracking."""
from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

import db
from auth import current_user, require_admin

router = APIRouter(tags=["library"])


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
    overdue = r["returned_at"] is None and r["due_at"] < db.iso(now)
    out = {
        "id": r["id"], "book_id": r["book_id"], "title": r["title"], "author": r["author"],
        "branch": r["branch"], "issued_at": r["issued_at"], "due_at": r["due_at"],
        "returned_at": r["returned_at"], "overdue": overdue,
        "days_overdue": (now - datetime.fromisoformat(r["due_at"])).days if overdue else 0,
    }
    if admin:
        out["user_name"], out["user_email"] = r["user_name"], r["user_email"]
    return out


def _pending_holds(conn, book_id):
    return conn.execute("SELECT id, user_id FROM holds WHERE book_id=? AND status='pending' ORDER BY id",
                        (book_id,)).fetchall()


def _queue_ahead(holds, user_id):
    """How many people are waiting before this user (everyone, if they have no hold)."""
    for n, h in enumerate(holds):
        if h["user_id"] == user_id:
            return n
    return len(holds)


def _book_exists(conn, book_id):
    if not conn.execute("SELECT 1 FROM books WHERE id=?", (book_id,)).fetchone():
        raise HTTPException(404, "Unknown book.")


# ---------- public ----------
@router.get("/branches")
def branches(conn=Depends(db.get_db)):
    return [r["branch"] for r in conn.execute("SELECT DISTINCT branch FROM copies ORDER BY branch")]


@router.get("/books/{book_id}")
def book_details(book_id: str, conn=Depends(db.get_db)):
    b = conn.execute("SELECT id,title,author,subjects,description,audience,series,isbn "
                     "FROM books WHERE id=?", (book_id,)).fetchone()
    if not b:
        raise HTTPException(404, "Unknown book.")
    avail = db.availability(conn, book_id)
    totals = {r["branch"]: r["total"] for r in
              conn.execute("SELECT branch,total FROM copies WHERE book_id=?", (book_id,))}
    out = dict(b)
    out["subjects"] = [s.strip() for s in b["subjects"].split(";") if s.strip()]
    out["branches"] = [{"branch": br, "total": totals[br], "available": avail.get((book_id, br), 0)}
                       for br in sorted(totals)]
    out["holds"] = len(_pending_holds(conn, book_id))
    return out


# ---------- student ----------
@router.post("/loans", status_code=201)
def issue_loan(body: LoanIn, user=Depends(current_user), conn=Depends(db.get_db)):
    branch = body.branch.upper().strip()
    conn.execute("BEGIN IMMEDIATE")          # lock so two people can't take the last copy
    try:
        _book_exists(conn, body.book_id)
        if conn.execute("SELECT COUNT(*) FROM loans WHERE user_id=? AND returned_at IS NULL",
                        (user["id"],)).fetchone()[0] >= db.MAX_LOANS:
            raise HTTPException(409, f"Loan limit reached ({db.MAX_LOANS} books). Return one first.")
        if conn.execute("SELECT 1 FROM loans WHERE user_id=? AND book_id=? AND returned_at IS NULL",
                        (user["id"], body.book_id)).fetchone():
            raise HTTPException(409, "You already have this book on loan.")
        avail = db.availability(conn, body.book_id)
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


@router.post("/loans/{loan_id}/return")
def return_loan(loan_id: int, user=Depends(current_user), conn=Depends(db.get_db)):
    row = conn.execute("SELECT * FROM loans WHERE id=?", (loan_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Unknown loan.")
    if row["user_id"] != user["id"] and user["role"] != "admin":
        raise HTTPException(403, "That isn't your loan.")
    returned = db.iso(db.now())
    cur = conn.execute("UPDATE loans SET returned_at=? WHERE id=? AND returned_at IS NULL",
                       (returned, loan_id))
    conn.commit()
    if cur.rowcount == 0:
        raise HTTPException(409, "Already returned.")
    return {"ok": True, "returned_at": returned, "was_overdue": row["due_at"] < returned}


@router.get("/loans/me")
def my_loans(status: str = Query("active", pattern="^(active|history|all)$"),
             user=Depends(current_user), conn=Depends(db.get_db)):
    sql = LOAN_SQL + " WHERE l.user_id=?"
    if status == "active":
        sql += " AND l.returned_at IS NULL ORDER BY l.due_at"
    elif status == "history":
        sql += " AND l.returned_at IS NOT NULL ORDER BY l.returned_at DESC LIMIT 50"
    else:
        sql += " ORDER BY l.issued_at DESC"
    return [_loan_json(r) for r in conn.execute(sql, (user["id"],))]


@router.post("/holds", status_code=201)
def place_hold(body: HoldIn, user=Depends(current_user), conn=Depends(db.get_db)):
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
        if sum(db.availability(conn, body.book_id).values()) > len(holds):
            raise HTTPException(409, "A copy is available now. Borrow it instead.")
        conn.execute("INSERT INTO holds(user_id,book_id,created_at) VALUES(?,?,?)",
                     (user["id"], body.book_id, db.iso(db.now())))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    position = len(holds) + 1
    return {"position": position, "message": f"Hold placed. You are number {position} in the queue."}


@router.get("/holds/me")
def my_holds(user=Depends(current_user), conn=Depends(db.get_db)):
    out = []
    for h in conn.execute(
            "SELECT h.id, h.book_id, b.title, b.author, h.created_at FROM holds h "
            "JOIN books b ON b.id=h.book_id WHERE h.user_id=? AND h.status='pending' ORDER BY h.id",
            (user["id"],)):
        queue = _pending_holds(conn, h["book_id"])
        position = _queue_ahead(queue, user["id"]) + 1
        ready = position <= sum(db.availability(conn, h["book_id"]).values())
        out.append({"id": h["id"], "book_id": h["book_id"], "title": h["title"], "author": h["author"],
                    "position": position, "ready": ready, "created_at": h["created_at"]})
    return out


@router.delete("/holds/{hold_id}")
def cancel_hold(hold_id: int, user=Depends(current_user), conn=Depends(db.get_db)):
    cur = conn.execute("UPDATE holds SET status='cancelled' WHERE id=? AND user_id=? AND status='pending'",
                       (hold_id, user["id"]))
    conn.commit()
    if cur.rowcount == 0:
        raise HTTPException(404, "Hold not found.")
    return {"ok": True}


# ---------- librarian ----------
@router.get("/admin/loans")
def admin_loans(status: str = Query("overdue", pattern="^(active|overdue|all)$"),
                _=Depends(require_admin), conn=Depends(db.get_db)):
    sql = LOAN_SQL
    args = ()
    if status == "active":
        sql += " WHERE l.returned_at IS NULL"
    elif status == "overdue":
        sql += " WHERE l.returned_at IS NULL AND l.due_at < ?"
        args = (db.iso(db.now()),)
    sql += " ORDER BY l.due_at LIMIT 500"
    return [_loan_json(r, admin=True) for r in conn.execute(sql, args)]
