"""

Smart Library Recommender - single-file MVP.

Run:
    pip install -r requirements.txt
    uvicorn app:app --reload

Endpoints:
    GET /similar/{book_id}?branch=MAIN&k=10
    GET /search?q=cozy+mystery+set+in+scotland&branch=MAIN&audience=adult
    GET /health

catalog.csv columns (required):
    id, title, author, subjects, description
  optional:
    audience   (e.g. adult / teen / children)
    available  (total copies on shelf right now, integer)
    checkouts  (lifetime checkout count, integer)
    series     (series name, used for dedupe)
  subjects: separate multiple headings with ";"

availability.csv (optional, enables branch filtering):
    id, branch, copies
"""
import math
import os

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastembed import TextEmbedding

CATALOG_PATH = os.getenv("CATALOG_PATH", "catalog.csv")
AVAIL_PATH = os.getenv("AVAIL_PATH", "availability.csv")
MODEL_NAME = os.getenv("MODEL_NAME", "BAAI/bge-small-en-v1.5")
# cache file is tied to the model name so switching models never reuses old vectors
CACHE_PATH = os.getenv("CACHE_PATH", "embeddings_" + MODEL_NAME.replace("/", "_") + ".npy")

# Hybrid scoring weights (tune these after a librarian spot-check)
W_EMB, W_SUBJ, W_AUD, W_POP = 0.70, 0.20, 0.10, 0.03
AVAILABLE_BONUS = 0.15      # pushes on-shelf items above unavailable ones
MAX_PER_AUTHOR = 2
CANDIDATES = 150            # pulled by embedding, then re-scored

# ---------- Load data ----------
books = pd.read_csv(CATALOG_PATH).fillna("")
for col, default in [("audience", ""), ("available", 0), ("checkouts", 0), ("series", "")]:
    if col not in books.columns:
        books[col] = default
books["id"] = books["id"].astype(str)
books["available"] = pd.to_numeric(books["available"], errors="coerce").fillna(0).astype(int)
books["checkouts"] = pd.to_numeric(books["checkouts"], errors="coerce").fillna(0)
books["audience"] = books["audience"].astype(str).str.lower().str.strip()

id_to_idx = {bid: i for i, bid in enumerate(books["id"])}
subject_sets = [
    {s.strip().lower() for s in str(x).split(";") if s.strip()} for x in books["subjects"]
]
pop = np.log1p(books["checkouts"].to_numpy(dtype=float))
pop = pop / pop.max() if pop.max() > 0 else pop

branch_copies = {}
if os.path.exists(AVAIL_PATH):
    av = pd.read_csv(AVAIL_PATH).fillna(0)
    av["id"] = av["id"].astype(str)
    for r in av.itertuples():
        branch_copies[(r.id, str(r.branch).upper())] = int(r.copies)

# ---------- Embeddings (cached to disk) ----------
model = TextEmbedding(MODEL_NAME)


def embed(batch):
    v = np.array(list(model.embed(batch)), dtype="float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)  # normalize -> dot product = cosine

texts = (
    books["title"].astype(str) + ". "
    + books["subjects"].astype(str).str.replace(";", ", ") + ". "
    + books["description"].astype(str)
).tolist()

if os.path.exists(CACHE_PATH) and np.load(CACHE_PATH).shape[0] == len(books):
    emb = np.load(CACHE_PATH)
else:
    emb = embed(texts)
    np.save(CACHE_PATH, emb)


# ---------- Helpers ----------
def copies_at(idx, branch):
    if branch:
        return branch_copies.get((books.at[idx, "id"], branch.upper()), 0)
    return int(books.at[idx, "available"])


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def build_results(scores, exclude_idx, branch, audience, k, source_subjects=None,
                  source_author=None, source_series=None):
    """Re-score candidates, apply filters, dedupe, return top-k dicts."""
    cand = np.argsort(-scores)[: CANDIDATES + 1]
    rows = []
    for i in cand:
        i = int(i)
        if i == exclude_idx:
            continue
        # audience filter: never mix adult titles into children's results
        if audience and books.at[i, "audience"] and books.at[i, "audience"] != audience:
            continue
        # skip same series as the source book
        if source_series and books.at[i, "series"] == source_series:
            continue

        shared = (source_subjects or set()) & subject_sets[i]
        subj = jaccard(source_subjects or set(), subject_sets[i])
        aud = 1.0 if audience and books.at[i, "audience"] == audience else 0.0
        copies = copies_at(i, branch)
        final = (
            W_EMB * float(scores[i])
            + W_SUBJ * subj
            + W_AUD * aud
            + W_POP * float(pop[i])
            + (AVAILABLE_BONUS if copies > 0 else 0.0)
        )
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
        reason = (
            "Shares subjects: " + ", ".join(sorted(shared)[:3])
            if shared else "Similar themes and tone"
        )
        out.append({
            "id": books.at[i, "id"],
            "title": books.at[i, "title"],
            "author": author,
            "audience": books.at[i, "audience"],
            "copies_available": copies,
            "status": "Available now" if copies > 0 else "Checked out - place a hold",
            "why": reason,
            "score": round(final, 4),
        })
        if len(out) >= k:
            break
    return out


# ---------- API ----------
app = FastAPI(title="Library Recommender")

# Lets the widget be embedded on another site. Replace "*" with your catalog's
# domain before going live.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])

HERE = os.path.dirname(os.path.abspath(__file__))


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(os.path.join(HERE, "index.html"))


@app.get("/books")
def browse(limit: int = Query(24, ge=1, le=100), offset: int = Query(0, ge=0),
           branch: str = "", audience: str = ""):
    """Plain catalog listing so the page has something to show before a search."""
    out = []
    for i in range(len(books)):
        if audience and books.at[i, "audience"] != audience.lower():
            continue
        copies = copies_at(i, branch)
        out.append({
            "id": books.at[i, "id"], "title": books.at[i, "title"],
            "author": books.at[i, "author"], "audience": books.at[i, "audience"],
            "copies_available": copies,
            "status": "Available now" if copies > 0 else "Checked out - place a hold",
            "why": "",
        })
    return out[offset: offset + limit]


@app.get("/health")
def health():
    return {"ok": True, "books": len(books)}


@app.get("/similar/{book_id}")
def similar(book_id: str, k: int = Query(10, ge=1, le=50),
            branch: str = "", audience: str = ""):
    if book_id not in id_to_idx:
        raise HTTPException(404, "Unknown book id")
    i = id_to_idx[book_id]
    aud = (audience or books.at[i, "audience"]).lower()
    scores = emb @ emb[i]
    return build_results(
        scores, i, branch, aud, k,
        source_subjects=subject_sets[i],
        source_author=books.at[i, "author"],
        source_series=books.at[i, "series"] or None,
    )


@app.get("/search")
def search(q: str, k: int = Query(10, ge=1, le=50),
           branch: str = "", audience: str = ""):
    qv = embed([q])[0]
    scores = emb @ qv
    return build_results(scores, -1, branch, audience.lower(), k)

import borrowing
borrowing.register(app, books, id_to_idx, branch_copies)
