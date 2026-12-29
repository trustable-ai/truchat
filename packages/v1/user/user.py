"""truchat accounts: register, sign in, who am I, sign out.

POST {"action": "register", "username", "password"}  create an account and sign in
POST {"action": "login", "username", "password"}     sign in
POST {"action": "logout"}                            sign out: the token is deleted, and so are the user's
                                                     mailbox and database sessions (mail-session:<owner>,
                                                     db-session:<owner>)
GET                                                  the signed-in user

Sign-in returns {"ok": true, "token", "user": {"id", "username"}, "expires_in"}.
Every other call sends the token as "Authorization: Bearer <token>" (or "token" in the JSON).
Passwords are stored only as bcrypt hashes in PostgreSQL; sessions are opaque tokens in Redis.

Failed sign-ins are limited without letting anyone lock someone else out:
- one caller (address) gets 10 wrong passwords per username, and 100 in all, per 15 minutes; then 429.
- the username itself is never locked: after 10 failures from anywhere, each attempt is only slowed down
  (at most 3 s), so the real user can still sign in from their own address.
"""
import hashlib
import json
import re
import time

import bcrypt

import session

USERS = """
CREATE TABLE IF NOT EXISTS truchat_users (
  id bigserial PRIMARY KEY, username text UNIQUE NOT NULL, password_hash text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now())"""
USERNAME = re.compile(r"[a-z0-9][a-z0-9._@-]{2,63}")
MIN_PASSWORD = 8
MAX_FAILURES = 10          # per caller and username
MAX_CALLER_FAILURES = 100  # per caller, all usernames
FAILURE_WINDOW = 15 * 60
MAX_DELAY = 3.0
# checked when the user does not exist, so a wrong name takes as long as a wrong password
DUMMY_HASH = bcrypt.hashpw(b"truchat-no-such-user", bcrypt.gensalt()).decode()


class UserError(Exception):
    """An error whose message is safe to show to the user."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def request_data(args):
    data = dict(args) if isinstance(args, dict) else {}
    body = data.get("body")
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except Exception:
            body = {}
    merged = dict(body) if isinstance(body, dict) else {}
    merged.update({k: v for k, v in data.items() if k != "body" and not k.startswith("__")})
    return merged


def ensure_users(pg):
    with pg.cursor() as cur:
        cur.execute(USERS)
    pg.commit()


def credentials(data):
    username = str(data.get("username") or "").strip().lower()
    password = str(data.get("password") or "")
    if not USERNAME.fullmatch(username):
        raise UserError("Username: 3 to 64 characters, letters, numbers and . _ @ -")
    if len(password) < MIN_PASSWORD:
        raise UserError(f"Password: at least {MIN_PASSWORD} characters")
    if len(password.encode()) > 72:
        raise UserError("Password: at most 72 bytes")
    return username, password


def signed_in(ctx, user):
    return {"ok": True, "token": session.create(ctx, user), "user": user, "expires_in": session.SESSION_TTL}


def register(ctx, data):
    username, password = credentials(data)
    pg = ctx.POSTGRESQL
    ensure_users(pg)
    hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    with pg.cursor() as cur:
        cur.execute("INSERT INTO truchat_users (username, password_hash) VALUES (%s, %s) "
                    "ON CONFLICT (username) DO NOTHING RETURNING id", (username, hashed))
        row = cur.fetchone()
    pg.commit()
    if not row:
        raise UserError("This username is already taken", 409)
    return signed_in(ctx, {"id": row[0], "username": username})


def caller(args):
    """Who is calling: the client address the platform forwards, hashed (it is only a counter key)."""
    headers = {str(k).lower(): str(v) for k, v in ((args.get("__ow_headers") or {}) if isinstance(args, dict) else {}).items()}
    address = (headers.get("x-forwarded-for") or "").split(",")[0].strip() or headers.get("x-real-ip", "").strip() or "unknown"
    return hashlib.sha256(address.encode()).hexdigest()[:16]


def failure_keys(ctx, username, who):
    return {"pair": session.redis_key(ctx, f"login-failures:{who}:{username}"),
            "caller": session.redis_key(ctx, f"login-failures-caller:{who}"),
            "user": session.redis_key(ctx, f"login-failures:{username}")}


def count(ctx, key):
    return int(ctx.REDIS.get(key) or 0)


def login(ctx, data, who="unknown"):
    username = str(data.get("username") or "").strip().lower()
    password = str(data.get("password") or "")
    if not username or not password:
        raise UserError("Username and password are required")
    keys = failure_keys(ctx, username, who)
    if count(ctx, keys["pair"]) >= MAX_FAILURES or count(ctx, keys["caller"]) >= MAX_CALLER_FAILURES:
        raise UserError("Too many failed sign-ins: try again in 15 minutes", 429)
    # many failures on this username from anywhere: slow down, never lock (that would lock the real user out)
    extra = count(ctx, keys["user"]) - MAX_FAILURES
    if extra > 0:
        time.sleep(min(MAX_DELAY, 0.25 * extra))
    pg = ctx.POSTGRESQL
    ensure_users(pg)
    with pg.cursor() as cur:
        cur.execute("SELECT id, password_hash FROM truchat_users WHERE username = %s", (username,))
        row = cur.fetchone()
    valid = bcrypt.checkpw(password.encode()[:72], (row[1] if row else DUMMY_HASH).encode())
    if not row or not valid:
        for key in keys.values():
            ctx.REDIS.incr(key)
            ctx.REDIS.expire(key, FAILURE_WINDOW)
        raise UserError("Wrong username or password", 401)
    ctx.REDIS.delete(keys["pair"])
    return signed_in(ctx, {"id": row[0], "username": username})


def end_services(ctx, user):
    """Sign-out also closes the user's mailbox (v1/mail) and database (v1/db) sessions."""
    if not user:
        return
    owner = session.owner_id(user)
    db_key = session.redis_key(ctx, f"db-session:{owner}")
    drop_sqlite_file(ctx, owner, ctx.REDIS.get(db_key))
    ctx.REDIS.delete(session.redis_key(ctx, f"mail-session:{owner}"), db_key)


def drop_sqlite_file(ctx, owner, raw):
    """A SQLite file uploaded to v1/db is kept only while its session lives: sign-out deletes it now,
    instead of leaving it to v1/db's sweep hours later. Only the user's own folder is touched."""
    try:
        key = (json.loads(raw) if raw else {}).get("key") or ""
        if key.startswith(f"databases/{owner}/") and ".." not in key and getattr(ctx, "S3_CLIENT", None) is not None:
            ctx.S3_CLIENT.delete_object(Bucket=ctx.S3_DATA, Key=key)
    except Exception as e:
        print("could not delete the SQLite file at sign-out:", e.__class__.__name__, e)


def main(args, ctx=None):
    data = request_data(args)
    method = (args.get("__ow_method") or "GET").upper()
    action = str(data.get("action") or "")
    try:
        if method == "POST" and action == "register":
            return {"body": register(ctx, data)}
        if method == "POST" and action == "login":
            return {"body": login(ctx, data, caller(args))}
        if method == "POST" and action == "logout":
            end_services(ctx, session.current_user(ctx, args, data))
            session.end(ctx, args, data)
            return {"body": {"ok": True}}
        if method == "GET":
            user = session.current_user(ctx, args, data)
            if not user:
                raise UserError("Not signed in or session expired", 401)
            return {"body": {"ok": True, "user": user}}
        raise UserError("Send action register, login or logout, or GET the signed-in user")
    except UserError as e:
        return {"statusCode": e.status, "body": {"ok": False, "error": str(e)}}
