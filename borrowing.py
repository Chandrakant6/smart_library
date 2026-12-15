"""
Demo borrowing feature: Borrow / Place hold.

This keeps state in memory and only simulates circulation. It does NOT talk
to your ILS. For real checkouts and holds, replace the body of `borrow()`
with a call to your ILS (Koha REST API, Evergreen, SIP2/NCIP, etc.).

Plug in by adding these two lines at the END of main.py:

    import borrowing
    borrowing.register(app, books, id_to_idx, branch_copies)

Every event is appended to borrow_log.csv (time, book_id, branch, action).
No patron information is stored.
"""
import csv
import os
import threading
from datetime import datetime, timezone

from fastapi import HTTPException


def register(app, books, id_to_idx, branch_copies, log_path=None):
    here = os.path.dirname(os.path.abspath(__file__))
    log_path = log_path or os.path.join(here, "borrow_log.csv")

    # Snapshot so the demo can be reset between runs
    orig_available = books["available"].copy()
    orig_branch = dict(branch_copies)
    holds = {}
    lock = threading.Lock()

    def log_event(book_id, branch, action):
        is_new = not os.path.exists(log_path)
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if is_new:
                w.writerow(["time", "book_id", "branch", "action"])
            w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        book_id, branch, action])

    @app.post("/borrow/{book_id}")
    def borrow(book_id: str, branch: str = ""):
        if book_id not in id_to_idx:
            raise HTTPException(404, "Unknown book id")
        i = id_to_idx[book_id]
        title = books.at[i, "title"]
        branch = branch.upper().strip()

        with lock:
            if branch_copies:
                if not branch:  # "Any branch": use the first branch with a copy
                    branch = next((b for (bid, b), c in branch_copies.items()
                                   if bid == book_id and c > 0), "")
                have = branch_copies.get((book_id, branch), 0) if branch else 0
            else:
                have = int(books.at[i, "available"])

            if have > 0:
                if branch_copies and branch:
                    branch_copies[(book_id, branch)] = have - 1
                books.at[i, "available"] = max(int(books.at[i, "available"]) - 1, 0)
                action, position = "borrowed", 0
                where = f" from {branch}" if branch else ""
                message = f"Borrowed \u201C{title}\u201D{where}."
            else:
                holds[book_id] = holds.get(book_id, 0) + 1
                action, position = "hold", holds[book_id]
                message = f"Hold placed on \u201C{title}\u201D. You're number {position} in the queue."

            if branch_copies and branch:
                remaining = branch_copies.get((book_id, branch), 0)
            else:
                remaining = int(books.at[i, "available"])
            log_event(book_id, branch, action)

        return {"action": action, "message": message,
                "copies_available": remaining, "hold_position": position}

    @app.post("/demo/reset")
    def reset():
        with lock:
            books["available"] = orig_available.copy()
            branch_copies.clear()
            branch_copies.update(orig_branch)
            holds.clear()
        return {"ok": True}
