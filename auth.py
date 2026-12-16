"""Registration, login and role checks. Sessions are opaque bearer tokens."""
import re
import time
from datetime import timedelta

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field

import db
import security

router = APIRouter(prefix="/auth", tags=["auth"])

SESSION_DAYS = 7
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MAX_FAILS, FAIL_WINDOW = 5, 600          # 5 wrong passwords per 10 minutes per email
_fails = {}


class RegisterIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    email: str = Field(max_length=200)
    password: str = Field(min_length=8, max_length=128)


class LoginIn(BaseModel):
    email: str = Field(max_length=200)
    password: str = Field(max_length=128)


def user_dict(row):
    return {"id": row["id"], "name": row["name"], "email": row["email"], "role": row["role"]}


def _create_session(conn, user_id):
    token = security.new_token()
    conn.execute("INSERT INTO sessions(token_hash,user_id,expires_at) VALUES(?,?,?)",
                 (security.token_hash(token), user_id,
                  db.iso(db.now() + timedelta(days=SESSION_DAYS))))
    conn.commit()
    return token


def _bearer(authorization: str) -> str:
    scheme, _, token = (authorization or "").partition(" ")
    return token if scheme.lower() == "bearer" else ""


def current_user(authorization: str = Header(default=""), conn=Depends(db.get_db)):
    token = _bearer(authorization)
    if not token:
        raise HTTPException(401, "Please log in.")
    row = conn.execute(
        "SELECT u.*, s.expires_at FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token_hash=?",
        (security.token_hash(token),)).fetchone()
    if not row or row["expires_at"] < db.iso(db.now()):
        raise HTTPException(401, "Session expired. Please log in again.")
    if not row["active"]:
        raise HTTPException(403, "This account has been disabled.")
    return row


def require_admin(user=Depends(current_user)):
    if user["role"] != "admin":
        raise HTTPException(403, "Librarian access only.")
    return user


@router.post("/register", status_code=201)
def register(body: RegisterIn, conn=Depends(db.get_db)):
    email = body.email.strip().lower()
    name = body.name.strip()
    if not EMAIL_RE.match(email):
        raise HTTPException(422, "Please enter a valid email address.")
    if not name:
        raise HTTPException(422, "Please enter your name.")
    if conn.execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone():
        raise HTTPException(409, "That email is already registered. Try logging in.")
    cur = conn.execute(
        "INSERT INTO users(name,email,password_hash,role,created_at) VALUES(?,?,?,?,?)",
        (name, email, security.hash_password(body.password), "student", db.iso(db.now())))
    conn.commit()
    row = conn.execute("SELECT * FROM users WHERE id=?", (cur.lastrowid,)).fetchone()
    return {"token": _create_session(conn, row["id"]), "user": user_dict(row)}


@router.post("/login")
def login(body: LoginIn, conn=Depends(db.get_db)):
    email = body.email.strip().lower()
    recent = [t for t in _fails.get(email, []) if time.time() - t < FAIL_WINDOW]
    if len(recent) >= MAX_FAILS:
        raise HTTPException(429, "Too many failed attempts. Try again in a few minutes.")
    row = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
    if not row or not security.verify_password(body.password, row["password_hash"]):
        _fails[email] = recent + [time.time()]
        raise HTTPException(401, "Invalid email or password.")
    if not row["active"]:
        raise HTTPException(403, "This account has been disabled.")
    _fails.pop(email, None)
    return {"token": _create_session(conn, row["id"]), "user": user_dict(row)}


@router.post("/logout")
def logout(authorization: str = Header(default=""), conn=Depends(db.get_db)):
    token = _bearer(authorization)
    if token:
        conn.execute("DELETE FROM sessions WHERE token_hash=?", (security.token_hash(token),))
        conn.commit()
    return {"ok": True}


@router.get("/me")
def me(user=Depends(current_user)):
    return user_dict(user)
