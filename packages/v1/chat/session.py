"""Signed-in truchat users: opaque session tokens kept in Redis.

The same file is copied into every action that needs the current user (v1/user, v1/docs, v1/chat, ...).
The browser sends the token as "Authorization: Bearer <token>" or as "token" in the JSON body.
The user is always read from Redis, never from an id sent by the browser.
"""
import json
import secrets

SESSION_TTL = 8 * 3600


def redis_key(ctx, name):
    return f"{getattr(ctx, 'REDIS_PREFIX', '') or ''}{name}"


def session_key(ctx, token):
    return redis_key(ctx, f"user-session:{token}")


def request_token(args, data=None):
    headers = (args.get("__ow_headers") if isinstance(args, dict) else None) or {}
    auth = next((str(v) for k, v in headers.items() if k.lower() == "authorization"), "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    data = data if data is not None else args
    return str((data or {}).get("token") or "").strip()


def create(ctx, user):
    """Start a session for {"id", "username"} and return its token."""
    token = secrets.token_urlsafe(32)
    ctx.REDIS.set(session_key(ctx, token), json.dumps({"id": user["id"], "username": user["username"]}), ex=SESSION_TTL)
    return token


def current_user(ctx, args, data=None):
    """The signed-in user {"id", "username"}, or None. Bad tokens, a missing Redis, anything else: None."""
    token = request_token(args, data)
    if not token or len(token) > 200 or getattr(ctx, "REDIS", None) is None:
        return None
    try:
        raw = ctx.REDIS.get(session_key(ctx, token))
        user = json.loads(raw) if raw else None
    except Exception as e:
        print("session lookup failed:", e)
        return None
    return user if isinstance(user, dict) and user.get("id") is not None else None


def end(ctx, args, data=None):
    token = request_token(args, data)
    if token:
        ctx.REDIS.delete(session_key(ctx, token))
    return token


def owner_id(user):
    """The value stored with each user's data (documents, emails, tables)."""
    return f"u{user['id']}"
