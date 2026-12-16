"""
Convert a MARC export (.mrc) from any ILS into catalog.csv for the recommender.

    pip install pymarc pandas
    python marc_to_csv.py export.mrc catalog.csv

Fields used:
    id          001 (falls back to 999$c, which Koha uses for biblionumber)
    title       245 $a $b
    author      100/110/700 $a
    subjects    650/651/655 $a (joined with ";")
    description 520 $a (falls back to 505 contents note)
    audience    008 position 22 (target audience code) or 521
    series      830 $a or 490 $a
    isbn        020 $a

Availability and checkout counts are NOT in MARC bib records. Export those
separately (see notes) and merge into catalog.csv or availability.csv.
"""
import re
import sys

import pandas as pd
from pymarc import MARCReader

AUDIENCE = {
    "a": "children", "b": "children", "c": "children",
    "d": "teen", "e": "adult", "f": "adult", "g": "",
}


def clean(s):
    s = re.sub(r"\s+", " ", s or "").strip()
    return s.strip(" /:;,.")


def first(rec, tag, code):
    for f in rec.get_fields(tag):
        v = f.get_subfields(code)
        if v:
            return clean(v[0])
    return ""


def audience(rec):
    f008 = rec["008"].data if rec["008"] else ""
    if len(f008) > 22 and f008[22] in AUDIENCE and AUDIENCE[f008[22]]:
        return AUDIENCE[f008[22]]
    text = " ".join(f.value().lower() for f in rec.get_fields("521"))
    if any(w in text for w in ("ages", "grade", "juvenile", "children")):
        return "children"
    if any(w in text for w in ("young adult", "teen", "ya")):
        return "teen"
    return "adult" if text else ""


def convert(src, dst):
    rows, skipped = [], 0
    with open(src, "rb") as fh:
        reader = MARCReader(fh, to_unicode=True, force_utf8=True, utf8_handling="replace")
        for rec in reader:
            if rec is None:
                skipped += 1
                continue
            bib_id = rec["001"].data.strip() if rec["001"] else first(rec, "999", "c")
            title = " ".join(x for x in [first(rec, "245", "a"), first(rec, "245", "b")] if x)
            if not bib_id or not title:
                skipped += 1
                continue

            subjects = []
            for tag in ("650", "651", "655"):
                for f in rec.get_fields(tag):
                    v = clean(" -- ".join(f.get_subfields("a")))
                    if v and v not in subjects:
                        subjects.append(v)

            desc = " ".join(clean(f.value()) for f in rec.get_fields("520")) \
                or " ".join(clean(f.value()) for f in rec.get_fields("505"))

            rows.append({
                "id": bib_id,
                "title": title,
                "author": first(rec, "100", "a") or first(rec, "110", "a") or first(rec, "700", "a"),
                "subjects": ";".join(subjects),
                "description": desc,
                "audience": audience(rec),
                "series": first(rec, "830", "a") or first(rec, "490", "a"),
                "isbn": first(rec, "020", "a"),
                "available": 0,
                "checkouts": 0,
            })

    df = pd.DataFrame(rows).drop_duplicates("id")
    df.to_csv(dst, index=False)

    print(f"Wrote {len(df)} records to {dst} (skipped {skipped})")
    print(f"  with description: {(df.description.str.len() > 30).mean():.0%}")
    print(f"  with subjects:    {(df.subjects != '').mean():.0%}")
    print(f"  with audience:    {(df.audience != '').mean():.0%}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python marc_to_csv.py export.mrc catalog.csv")
    convert(sys.argv[1], sys.argv[2])
