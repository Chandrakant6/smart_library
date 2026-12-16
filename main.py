"""
Smart Library Recommender - API.

Run:
    pip install -r requirements.txt
    uvicorn main:app --reload

First start: creates library.db from catalog.csv / availability.csv and prints
the librarian login (or set ADMIN_EMAIL / ADMIN_PASSWORD first).
"""
import hashlib
import os

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastembed import TextEmbedding

import auth
import db
import library

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = os.getenv("MODEL_NAME", "BAAI/bge-small-en-v1.5")
CACHE_PATH = os.getenv("CACHE_PATH", os.path.join(
    HERE, "embeddings_" + MODEL_NAME.replace("/", "_") + ".npz"))

# Hybrid scoring weights (tune these after a librarian spot-check)
W_EMB, W_SUBJ, W_AUD, W_POP = 0.70, 0.20, 0.10, 0.03
AVAILABLE_BONUS = 0.15      # pushes on-shelf items above unavailable ones
MAX_PER_AUTHOR = 2
CANDIDATES = 150            # pulled by embedding, then re-scored

# ---------- Load data from SQLite ----------
db.init()
books = db.load_books_df()
if books.empty:
    raise SystemExit("No books in the database. Put a catalog.csv next to main.py and delete library.db.")
ids = books["id"].tolist()
id_to_idx = {bid: i for i, bid in enumerate(ids)}
subject_sets = [{s.strip().lower() for s in str(x).split(";") if s.strip()} for x in books["subjects"]]

# ---------- Embeddings (cached; re-computed automatically when the text changes) ----------
model = TextEmbedding(MODEL_NAME)


def embed(batch):
    v = np.array(list(model.embed(batch)), dtype="float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)  # normalized: dot product = cosine


texts = (
    books["title"].astype(str) + ". "
    + books["subjects"].astype(str).str.replace(";", ", ") + ". "
    + books["description"].astype(str)
).tolist()
cache_key = hashlib.sha1("\n".join(texts).encode("utf-8")).hexdigest()

emb = None
if os.path.exists(CACHE_PATH):
    cached = np.load(CACHE_PATH, allow_pickle=False)
    if str(cached["key"]) == cache_key:
        emb = cached["emb"]
if emb is None:
    emb = embed(texts)
    np.savez(CACHE_PATH, emb=emb, key=np.array(cache_key))


# ---------- Live availability / popularity (read from the DB on every request) ----------
def snapshot():
    with db.session() as conn:
        avail = db.availability(conn)
        counts = db.checkout_counts(conn)
    by_book = {}
    for (bid, _), n in avail.items():
        by_book[bid] = by_book.get(bid, 0) + n
    pop = np.log1p(np.array([counts.get(b, 0) for b in ids], dtype=float))
    if pop.max() > 0:
        pop = pop / pop.max()
    return {"avail": avail, "by_book": by_book, "pop": pop}


def copies_for(book_id, branch, snap):
    if branch:
        return snap["avail"].get((book_id, branch), 0)
    return snap["by_book"].get(book_id, 0)


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def build_results(scores, exclude_idx, branch, audience, k, snap, source_subjects=None,
                  source_author=None, source_series=None):
    """Re-score candidates, apply filters, dedupe, return top-k dicts."""
    cand = np.argsort(-scores)[: CANDIDATES + 1]
    rows = []
    for i in cand:
        i = int(i)
        if i == exclude_idx:
            continue
        if audience and books.at[i, "audience"] and books.at[i, "audience"] != audience:
            continue  # never mix adult titles into children's results
        if source_series and books.at[i, "series"] == source_series:
            continue

        shared = (source_subjects or set()) & subject_sets[i]
        subj = jaccard(source_subjects or set(), subject_sets[i])
        aud = 1.0 if audience and books.at[i, "audience"] == audience else 0.0
        copies = copies_for(ids[i], branch, snap)
        final = (W_EMB * float(scores[i]) + W_SUBJ * subj + W_AUD * aud
                 + W_POP * float(snap["pop"][i]) + (AVAILABLE_BONUS if copies > 0 else 0.0))
        rows.append((final, i, copies, shared))

    rows.sort(key=lambda r: -r[0])

    out, per_author = [], {}
    for final, i, copies, shared in rows:
        author = books.at[i, "author"]
        if per_author.get(author, 0) >= MAX_PER_AUTHOR:
            continue
        per_author[author] = per_author.get(author, 0) + 1
        if source_author and author == source_author and per_author[author] > 1:
            continue
        out.append({
            "id": ids[i], "title": books.at[i, "title"], "author": author,
            "audience": books.at[i, "audience"], "copies_available": copies,
            "status": "Available now" if copies > 0 else "Checked out - place a hold",
            "why": ("Shares subjects: " + ", ".join(sorted(shared)[:3])) if shared
                   else "Similar themes and tone",
            "score": round(final, 4),
        })
        if len(out) >= k:
            break
    return out


# ---------- API ----------
app = FastAPI(title="Library Recommender")

# Restrict this to your catalog's domain in production, e.g. CORS_ORIGINS=https://library.example.org
app.add_middleware(CORSMiddleware,
                   allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
                   allow_methods=["*"], allow_headers=["Authorization", "Content-Type"])
app.include_router(auth.router)
app.include_router(library.router)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(os.path.join(HERE, "index.html"))


@app.get("/health")
def health():
    return {"ok": True, "books": len(books)}


@app.get("/books")
def browse(limit: int = Query(24, ge=1, le=100), offset: int = Query(0, ge=0),
           branch: str = "", audience: str = ""):
    snap, branch = snapshot(), branch.upper().strip()
    out = []
    for i in range(len(books)):
        if audience and books.at[i, "audience"] != audience.lower():
            continue
        copies = copies_for(ids[i], branch, snap)
        out.append({"id": ids[i], "title": books.at[i, "title"], "author": books.at[i, "author"],
                    "audience": books.at[i, "audience"], "copies_available": copies,
                    "status": "Available now" if copies > 0 else "Checked out - place a hold",
                    "why": ""})
    return out[offset: offset + limit]


@app.get("/similar/{book_id}")
def similar(book_id: str, k: int = Query(10, ge=1, le=50), branch: str = "", audience: str = ""):
    if book_id not in id_to_idx:
        raise HTTPException(404, "Unknown book id")
    i = id_to_idx[book_id]
    aud = (audience or books.at[i, "audience"]).lower()
    return build_results(emb @ emb[i], i, branch.upper().strip(), aud, k, snapshot(),
                         source_subjects=subject_sets[i], source_author=books.at[i, "author"],
                         source_series=books.at[i, "series"] or None)


@app.get("/search")
def search(q: str, k: int = Query(10, ge=1, le=50), branch: str = "", audience: str = ""):
    return build_results(emb @ embed([q])[0], -1, branch.upper().strip(), audience.lower(), k, snapshot())
