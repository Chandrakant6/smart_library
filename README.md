# Smart Library Recommender

A small, fast book recommendation service for a library catalog. It finds similar books and answers natural-language searches ("a cozy mystery set in Scotland"), and it knows what is on the shelf at each branch.

It uses text embeddings of each book's title, subjects, and description, so it needs **no patron data** and works for brand-new books immediately.

## Features

- **More like this:** similar books, blended from embedding similarity, shared subject headings, audience match, and a small popularity nudge
- **Natural-language search** over the whole collection
- **Availability-aware:** copies on the shelf rank above checked-out titles
- **Branch filter**, **audience filter** (children / teen / adult), and "available now only"
- **Variety rules:** at most 2 books per author, and the source book's own series is skipped
- **"Why this?" labels** that show shared subjects
- **Demo borrowing:** Borrow / Place hold buttons with live availability updates
- **Single-page frontend** served by the API itself

## Project layout

| File | Purpose |
|---|---|
| `main.py` | FastAPI service: embeddings, scoring, filters, endpoints |
| `index.html` | Search page (served at `/`) |
| `borrowing.py` | Demo Borrow / Hold module (in-memory, no ILS) |
| `catalog.csv` | Book data (60-book sample included) |
| `availability.csv` | Copies per branch (optional) |
| `requirements.txt` | Python dependencies |

## Quick start

Requires Python 3.9+ and internet access on first run (the embedding model, about 100-130 MB, is downloaded once).

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://localhost:8000. Interactive API docs are at http://localhost:8000/docs.

The first start embeds the catalog and caches the vectors in `embeddings_<model>.npy`, so later starts are fast. The cache refreshes automatically when the number of books changes. If you edit existing descriptions without adding or removing books, delete the cache file to force a re-embed.

## Using your own catalog

### `catalog.csv`

| Column | Required | Notes |
|---|---|---|
| `id` | yes | Unique per book |
| `title`, `author` | yes | |
| `subjects` | yes | Separate headings with `;` |
| `description` | yes | The more text, the better the matches |
| `audience` | no | `children`, `teen`, or `adult` |
| `available` | no | Total copies on the shelf now (used when no branch is chosen) |
| `checkouts` | no | Lifetime checkouts, used for the popularity nudge |
| `series` | no | Used to avoid recommending the same series |

### `availability.csv` (optional, enables branch filtering)

```
id,branch,copies
1,MAIN,2
1,NORTH,0
```

`id` must match `catalog.csv`. Branch codes must match the options in `index.html` (see `BRANCHES`). Matching ignores case but not spelling.

## API

| Endpoint | Description |
|---|---|
| `GET /` | The search page |
| `GET /books?limit=24&offset=0&branch=&audience=` | Browse the catalog |
| `GET /similar/{id}?k=10&branch=&audience=` | Books similar to one book |
| `GET /search?q=...&k=10&branch=&audience=` | Natural-language search |
| `POST /borrow/{id}?branch=` | Demo borrow, or hold if no copy is available |
| `POST /demo/reset` | Restore original demo availability |
| `GET /health` | Status and book count |

Result fields: `id`, `title`, `author`, `audience`, `copies_available`, `status`, `why`, `score`.

## Configuration

Environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_NAME` | `BAAI/bge-small-en-v1.5` | Any model from fastembed's supported list |
| `CATALOG_PATH` | `catalog.csv` next to `main.py` | |
| `AVAIL_PATH` | `availability.csv` next to `main.py` | |
| `CACHE_PATH` | `embeddings_<model>.npy` | |

List the models your fastembed version supports:

```bash
python -c "from fastembed import TextEmbedding; print([m['model'] for m in TextEmbedding.list_supported_models()])"
```

Examples: `BAAI/bge-base-en-v1.5` (higher quality, slower), `sentence-transformers/all-MiniLM-L6-v2` (small and fast).

## Tuning

At the top of `main.py`:

| Setting | Effect |
|---|---|
| `W_EMB` | Weight of text similarity (themes and tone) |
| `W_SUBJ` | Weight of shared subject headings |
| `W_AUD` | Bonus for matching audience |
| `W_POP` | Popularity nudge from checkouts |
| `AVAILABLE_BONUS` | How strongly on-shelf items outrank checked-out ones |
| `MAX_PER_AUTHOR` | Variety cap |

Change one value at a time and re-test the same 10-15 books you know well. Having a librarian review sample results is the most effective quality check.

## Demo borrowing

`borrowing.py` simulates circulation: **Borrow** lowers the copy count at the chosen branch, and **Place hold** adds to an in-memory queue. Search and recommendations reflect changes immediately. Events are appended to `borrow_log.csv` (time, book, branch, action) with no patron information.

It is a demo only:

- No login, due dates, or returns
- State is lost on restart (use "Reset demo availability" in the page, or `POST /demo/reset`, between demos)
- It does not connect to your ILS


## Before going live

- Restrict CORS in `main.py`: replace `allow_origins=["*"]` with your catalog's domain
- Remove the demo borrowing hook (the last two lines of `main.py`) or replace it with a real ILS integration
- Refresh availability from your ILS on a schedule (for example nightly) and restart the service, or add a refresh job
- Run behind a production server, for example `uvicorn main:app --host 0.0.0.0 --port 8000` behind nginx
- Keep personalization opt-in and aggregate, in line with library privacy norms

## Troubleshooting

| Problem | Fix |
|---|---|
| Model "not supported" error | Check the exact name (for example `sentence-transformers/all-MiniLM-L6-v2`, with the "s") against the supported-model list command above |
| Every book unavailable when a branch is selected | `availability.csv` was not found or its `id` / `branch` values don't match. Check that the file sits next to `main.py` and the branch codes match the dropdown |
| Results look the same after changing the model or data | Delete the `embeddings_*.npy` cache file |
| Page shows "Couldn't reach the recommendation service" | The server isn't running, or `API` in `index.html` points to the wrong host |
| Poor matches for some books | Those books likely have missing or very short descriptions. Add more text or genre tags |

## Roadmap ideas

- Anonymous "patrons also borrowed" signal from circulation data
- Staff picks and curated lists as small score boosts
- Grouping print, ebook, and audiobook editions into one work
- Click and checkout logging to tune weights with real data
- Real holds and checkouts through your ILS
