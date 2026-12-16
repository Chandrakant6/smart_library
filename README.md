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
| Overdue tracking | Done (librarian API) |
| Content-based recommendations | Done |
| Ratings and reviews, favourites / wishlist | Planned |
| Admin web panel (add/edit/delete books, manage students, dashboard, popular books) | Planned |
| Collaborative filtering + hybrid recommender | Planned |

## Project layout

| File | Purpose |
|---|---|
| `main.py` | App entry: recommender, search, browse, serves the page |
| `auth.py` | Registration, login, logout, role checks |
| `library.py` | Book details, issue / return, holds, overdue list |
| `db.py` | SQLite schema, first-run seeding, shared queries |
| `security.py` | Password hashing and token helpers |
| `index.html` | Single-page frontend (served at `/`) |
| `catalog.csv`, `availability.csv` | Seed data (60-book sample) |
| `make_sample.py` | Regenerates the sample CSVs |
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
1. creates `library.db` and imports `catalog.csv` and `availability.csv`,
2. creates the librarian account (`admin@library.local` by default; the generated password is printed once in the console),
3. embeds the catalog and caches the vectors in `embeddings_<model>.npz` (re-computed automatically if book text changes).

To start over, stop the server and delete `library.db`.

### Demo data

With the sample files, books marked as having 0 copies are seeded as "on loan" to a **Demo Reader** account (some of them overdue), so holds and the overdue list have something to show. Disable with `SEED_DEMO_LOANS=0` (before the first start). Real deployments should start with `SEED_DEMO_LOANS=0`.

## Accounts and roles

- **Student:** anyone can register at the page. Can search, borrow, return, hold.
- **Librarian (admin):** created on first start. Can view all active and overdue loans and return any loan.

Passwords are hashed with PBKDF2-SHA256. Sessions are random bearer tokens (7 days); only a hash of each token is stored. Repeated failed logins for an email are throttled.

## Borrowing rules

- Loan period: 14 days (`LOAN_DAYS`); limit: 5 books at a time per student (`MAX_LOANS`).
- Availability = copies owned at the branch minus loans not yet returned.
- If nothing is available, a student can place a **hold**. Copies that come back go to the front of the queue first: someone not in the queue can't take a copy that the waiting patrons should get.
- Issuing is done in a locked transaction so two people can't take the last copy.

## Using your own catalog

### `catalog.csv`

| Column | Required | Notes |
|---|---|---|
| `id` | yes | Unique per book |
| `title`, `author`, `subjects`, `description` | yes | Separate subjects with `;`. More text gives better matches |
| `audience` | no | `children`, `teen` or `adult` |
| `series` | no | Used to avoid recommending the same series |
| `checkouts` | no | Past checkout count (feeds the popularity nudge) |
| `available` | no | Copies when there is no `availability.csv` (single branch `MAIN`) |

### `availability.csv` (optional)

```
id,branch,copies
1,MAIN,2
1,NORTH,0
```

One row per book and branch. Branch codes are stored in upper case. Every book gets at least one copy.

### From an ILS export

```bash
pip install pymarc pandas
python marc_to_csv.py export.mrc catalog.csv
```

Delete `library.db` afterwards so the new catalog is imported. (The seed files are only read when the database is empty.)

## API summary

Public: `GET /`, `/books`, `/books/{id}`, `/similar/{id}`, `/search`, `/branches`, `/health`

Auth: `POST /auth/register`, `/auth/login`, `/auth/logout`, `GET /auth/me`

Student (Bearer token): `POST /loans`, `POST /loans/{id}/return`, `GET /loans/me?status=active|history|all`, `POST /holds`, `GET /holds/me`, `DELETE /holds/{id}`

Librarian: `GET /admin/loans?status=overdue|active|all`

Send the token as `Authorization: Bearer <token>`. Full details and a try-it-out UI are at `/docs`.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_NAME` | `BAAI/bge-small-en-v1.5` | Any model from fastembed's supported list |
| `DB_PATH` | `library.db` next to `main.py` | SQLite file |
| `ADMIN_EMAIL`, `ADMIN_PASSWORD` | `admin@library.local`, generated | First-run librarian account |
| `LOAN_DAYS`, `MAX_LOANS` | `14`, `5` | Borrowing rules |
| `SEED_DEMO_LOANS` | `1` | Seed demo loans for 0-copy rows (first run only) |
| `CORS_ORIGINS` | `*` | Comma-separated allowed origins; restrict in production |
| `CATALOG_PATH`, `AVAIL_PATH`, `CACHE_PATH` | next to `main.py` | File locations |

List the models your fastembed version supports:

```bash
python -c "from fastembed import TextEmbedding; print([m['model'] for m in TextEmbedding.list_supported_models()])"
```

## Tuning the recommender

At the top of `main.py`: `W_EMB` (text similarity), `W_SUBJ` (shared subjects), `W_AUD` (audience match), `W_POP` (popularity), `AVAILABLE_BONUS` (on-shelf first), `MAX_PER_AUTHOR`. Change one at a time and re-test the same 10-15 books you know well.

## Before going live

- Set `ADMIN_PASSWORD`, `SEED_DEMO_LOANS=0`, and `CORS_ORIGINS` to your domain
- Serve over HTTPS (tokens are sent in a header)
- Back up `library.db` regularly
- If you add or edit books directly in the database, restart the server (the recommender loads books at startup)

## Troubleshooting

| Problem | Fix |
|---|---|
| Model "not supported" | Check the exact name (`sentence-transformers/all-MiniLM-L6-v2`, with the "s") against the supported-model list |
| Lost the generated admin password | Delete `library.db` to start over, or set `ADMIN_PASSWORD` first |
| Changed the catalog but nothing changed | The CSVs are only imported into an empty database. Delete `library.db` |
| Everything unavailable at one branch | Branch codes in `availability.csv` must match what you select; they are stored in upper case |
| "Couldn't reach the recommendation service" | The server isn't running, or `API` in `index.html` points to the wrong host |

## Next steps

1. Ratings, reviews and a wishlist
2. Admin web panel: book CRUD, student management, dashboard, popular books
3. Collaborative filtering and a hybrid recommender using loans and ratings, evaluated with precision@k on held-out borrowings
