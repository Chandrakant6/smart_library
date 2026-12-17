# Smart Library Recommender

A library management system with an AI book recommender, built with **FastAPI + SQLite**.

Students can register, search, borrow and return books, place holds, and see their reading history. The recommender finds similar books and answers natural-language searches ("a cozy mystery set in Scotland"), ranking copies that are on the shelf first. Librarians can see overdue loans.

The recommender uses text embeddings of each book's title, subjects and description, so it works for brand-new books and needs no patron data.

## Status

| Area | Status |
|---|---|
| Student registration / login | Done |
| Search (semantic), browse, book details, filters | Done |
| Issue / return with due dates and loan limit | Done |
| Holds (reservation queue) | Done |
| Reading history | Done (API + "My loans" page) |
| Overdue tracking | Done (librarian API + Admin panel) |
| Content-based recommendations | Done |
| Admin web panel (add/edit/delete books, manage students, dashboard, popular books) | Done |
| Ratings and reviews, favourites / wishlist | Planned |
| Collaborative filtering + hybrid recommender | Planned |

## Project layout

| File | Purpose |
|---|---|
| `main.py` | App entry: recommender, search, browse, circulation (loans/holds/overdue), serves the page |
| `auth.py` | Registration, login, logout, role checks |
| `db.py` | SQLite schema, first-run seeding, shared queries |
| `security.py` | Password hashing and token helpers |
| `index.html` | Single-page frontend (served at `/`) |
| `catalog.sql` | Real 350-book SQL dataset (from Open Library) |
| `fetch_catalog.py` | Downloads real books from Open Library directly into `catalog.sql` and `library.db` |
| `marc_to_csv.py` | Converts a MARC export from any ILS into `catalog.csv` |

## Quick start

Requires Python 3.9+ and internet access on first run (the embedding model, about 100-130 MB, downloads once).

```bash
pip install -r requirements.txt
export ADMIN_PASSWORD='choose-a-strong-password'   # optional; otherwise one is generated and printed
uvicorn main:app --reload
```

Open http://localhost:8000. API docs are at http://localhost:8000/docs.

On the **first start** the app:
1. creates `library.db` and imports `catalog.sql` (or `catalog.csv` if `catalog.sql` is absent),
2. creates the librarian account (`admin@library.local` by default; the generated password is printed once in the console),
3. embeds the catalog and caches the vectors in `embeddings_<model>.npz` (re-computed automatically if book text changes).

To start over, stop the server and delete `library.db`.

### Demo data

When `SEED_DEMO_LOANS=1` (default on first run), roughly 25% of single-copy books are seeded as "on loan" to a **Demo Reader** account (some of them overdue), so holds and the overdue list have realistic activity to show. Disable with `SEED_DEMO_LOANS=0` before the first start in production.

## Accounts and roles

- **Student:** anyone can register at the page. Can search, borrow, return, hold.
- **Librarian (admin):** created on first start. Can view all active and overdue loans and return any loan.

Passwords are hashed with PBKDF2-SHA256. Sessions are random bearer tokens (7 days); only a hash of each token is stored. Repeated failed logins for an email are throttled (in memory, single-process — resets on restart).

## Borrowing rules

- Loan period: 14 days (`LOAN_DAYS`); limit: 5 books at a time per student (`MAX_LOANS`).
- Availability = copies owned minus loans not yet returned.
- If nothing is available, a student can place a **hold**. Copies that come back go to the front of the queue first: someone not in the queue can't take a copy that the waiting patrons should get.
- Issuing is done in a locked transaction so two people can't take the last copy.

## Using your own catalog

### `catalog.csv`

| Column | Required | Notes |
|---|---|---|
| `id` | yes | Unique per book |
| `title`, `author`, `subjects`, `description` | yes | Separate subjects with `;`. More text gives better matches |
| `audience` | no | `children`, `teen` or `adult`. Blank defaults to `adult` so unclassified titles never appear in children's/teen searches |
| `series` | no | Used to avoid recommending the same series |
| `checkouts` | no | Past checkout count (feeds the popularity nudge) |
| `copies` (or `available`) | no | Number of copies per book (defaults to 1) |

### From an ILS export

```bash
pip install pymarc pandas
python marc_to_csv.py export.mrc catalog.csv
```

Delete `library.db` afterwards so the new catalog is imported. (The seed files are only read when the database is empty.)

### Refreshing from Open Library

```bash
python fetch_catalog.py --target 350 --contact you@school.edu
```

Downloads real books with descriptions, subjects, and ISBNs directly into `catalog.sql` and `library.db` (no CSV files), cached in `.ol_cache/` so an interrupted run resumes.

## API summary

Public: `GET /`, `/books`, `/books/{id}`, `/similar/{id}`, `/search`, `/health`

Auth: `POST /auth/register`, `/auth/login`, `/auth/logout`, `GET /auth/me`

Student (Bearer token): `POST /loans`, `POST /loans/{id}/return`, `GET /loans/me?status=active|history|all`, `POST /holds`, `GET /holds/me`, `DELETE /holds/{id}`

Librarian: `GET /admin/summary`, `GET /admin/loans?status=overdue|active|all`, `GET /admin/books`, `POST /admin/books`, `PUT /admin/books/{id}`, `DELETE /admin/books/{id}`, `GET /admin/users`, `PATCH /admin/users/{id}`

`/books`, `/similar/{id}` and `/search` accept `audience` and `available_only=1` query parameters.

Send the token as `Authorization: Bearer <token>`. Full details and a try-it-out UI are at `/docs`.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_NAME` | `BAAI/bge-small-en-v1.5` | Any model from fastembed's supported list |
| `DB_PATH` | `library.db` next to `main.py` | SQLite file |
| `ADMIN_EMAIL`, `ADMIN_PASSWORD` | `admin@library.local`, generated | First-run librarian account |
| `LOAN_DAYS`, `MAX_LOANS` | `14`, `5` | Borrowing rules |
| `SEED_DEMO_LOANS` | `1` | Seed demo loans on a subset of single-copy books (first run only) |
| `CORS_ORIGINS` | `*` | Comma-separated allowed origins; restrict in production |
| `SQL_CATALOG_PATH`, `CATALOG_PATH`, `CACHE_PATH` | next to `main.py` | File locations |

List the models your fastembed version supports:

```bash
python -c "from fastembed import TextEmbedding; print([m['model'] for m in TextEmbedding.list_supported_models()])"
```

## Tuning the recommender

At the top of `main.py`: `W_EMB` (text similarity), `W_SUBJ` (shared subjects), `W_POP` (popularity), `AVAILABLE_BONUS` (on-shelf first). Change one at a time and re-test the same 10-15 books you know well.

The recommender scores every book in the catalog (no candidate pre-filter), so there is no `MAX_PER_AUTHOR` cap — a prolific author can fill the top of a result list. Add a cap in `_build_results` if that becomes a problem for your catalog.

Audience is a hard filter when set: children's results never include adult titles and vice versa. It is not a ranking weight.

## Before going live

- Set `ADMIN_PASSWORD`, `SEED_DEMO_LOANS=0`, and `CORS_ORIGINS` to your domain
- Serve over HTTPS (tokens are sent in a header)
- Back up `library.db` regularly
- If you add or edit books directly in the database, restart the server (the recommender loads books at startup)
- Login throttling is in-memory: it resets on restart and is not shared across workers. Move it to SQLite if you run multiple workers

## Troubleshooting

| Problem | Fix |
|---|---|
| Model "not supported" | Check the exact name (`sentence-transformers/all-MiniLM-L6-v2`, with the "s") against the supported-model list |
| Lost the generated admin password | Delete `library.db` to start over, or set `ADMIN_PASSWORD` first |
| Changed the catalog but nothing changed | Seed files are only imported into an empty database. Delete `library.db` |
| "Couldn't reach the recommendation service" | The server isn't running, or `API` in `index.html` points to the wrong host |

## Next steps

1. Ratings, reviews and a wishlist
2. Collaborative filtering and a hybrid recommender using loans and ratings, evaluated with precision@k on held-out borrowings
