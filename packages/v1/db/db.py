"""Database import for truchat: remote tables -> PostgreSQL copy and Milvus search.

Every call except login needs the session token, as "Authorization: Bearer <token>" or as "token" in the JSON.

POST {"action": "login", "engine": "postgresql|mysql|sqlserver|oracle", "host", "port", "database", "username", "password", "tls"}
POST {"action": "login", "engine": "sqlite", "file": "<base64>"}
     files over 700 KB are sent in parts, with "upload", "part" and "parts": see uploads.py
     returns {"token"}; for Oracle, "database" is the service name
POST {"action": "tables"}                                       tables of the remote database
POST {"action": "import", "schema", "table", "limit": 1000}     copy a table; importing it again replaces the copy
POST {"action": "search", "query": "...", "limit": 5}           search the imported rows
POST {"action": "logout"}                                       also deletes an uploaded SQLite file
GET                                                             imported tables
GET ?schema=...&table=...&offset=0&limit=50                     rows of an imported table
DELETE {"schema", "table"}                                      delete one copy, or every copy without "table"

The remote database is only read.
"""
import hashlib
import ipaddress
import json
import os
import re
import secrets
import socket
import tempfile
import traceback

import databases
import storage
import uploads

SESSION_TTL = 8 * 3600
MAX_ROWS = 5000
SQLITE_PREFIX = "databases/"


class UserError(Exception):
    """An error whose message is safe to show to the user."""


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


def request_token(args, data):
    headers = args.get("__ow_headers") or {}
    auth = next((str(v) for k, v in headers.items() if k.lower() == "authorization"), "")
    return auth[7:].strip() if auth.lower().startswith("bearer ") else str(data.get("token") or "").strip()


def number(data, name, default, low, high):
    try:
        return max(low, min(int(data.get(name) or default), high))
    except (TypeError, ValueError):
        raise UserError(f"{name} must be a number")


def session_key(ctx, token):
    return f"{ctx.REDIS_PREFIX or ''}db-session:{token}"


def check_host(value):
    """The endpoint is public: do not let it reach this machine or the services of the cluster by name."""
    host = str(value or "").strip().lower().rstrip(".")
    if not re.fullmatch(r"[a-z0-9_-]+(\.[a-z0-9_-]+)+", host) or host.endswith((".local", ".svc", ".localhost", ".internal")):
        raise UserError("Invalid database host")
    try:
        addresses = {ipaddress.ip_address(i[4][0]) for i in socket.getaddrinfo(host, None)}
    except OSError:
        raise UserError("Database host not found")
    if any(a.is_loopback or a.is_link_local or a.is_unspecified or a.is_multicast for a in addresses):
        raise UserError("Invalid database host")
    return host


def digest(*parts):
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:32]


class Remote:
    """An open connection to the remote database of a session."""

    def __init__(self, ctx, record):
        self.ctx, self.record, self.path, self.conn = ctx, dict(record), None, None

    def __enter__(self):
        try:
            if self.record["engine"] == "sqlite":
                data = self.ctx.S3_CLIENT.get_object(Bucket=self.ctx.S3_DATA, Key=self.record["key"])["Body"].read()
                handle, self.path = tempfile.mkstemp(suffix=".db")
                with os.fdopen(handle, "wb") as f:
                    f.write(data)
                self.record["path"] = self.path
            self.conn = databases.connect(self.record)
            return self
        except Exception:
            self.__exit__()
            raise

    def __exit__(self, *_):
        try:
            if self.conn is not None:
                self.conn.close()
        except Exception:
            pass
        if self.path:
            os.unlink(self.path)

    def tables(self):
        return databases.list_tables(self.conn, self.record)


def drop_file(ctx, record):
    """An uploaded SQLite database is kept only while its session needs it."""
    if record.get("key"):
        ctx.S3_CLIENT.delete_object(Bucket=ctx.S3_DATA, Key=record["key"])


def login(ctx, data):
    engine = str(data.get("engine") or "").strip().lower()
    if engine == "sqlite":
        try:
            content, reply = uploads.receive(ctx, data)
        except ValueError as e:
            raise UserError(f"Invalid file: {e}")
        if reply:
            return reply
        if not content.startswith(b"SQLite format 3\0"):
            raise UserError("file must be a SQLite database, in base64")
        # the content is the credential: only who has the same file gets the same account
        account = digest("sqlite", hashlib.sha256(content).hexdigest())
        record = {"engine": engine, "key": f"{SQLITE_PREFIX}{secrets.token_hex(16)}.db", "account": account}
        ctx.S3_CLIENT.put_object(Bucket=ctx.S3_DATA, Key=record["key"], Body=content)
    elif engine in databases.PORTS:
        missing = [k for k in ("host", "database", "username", "password") if not data.get(k)]
        if missing:
            raise UserError(f"Missing: {', '.join(missing)}")
        record = {"engine": engine, "host": check_host(data["host"]), "port": number(data, "port", databases.PORTS[engine], 1, 65535),
                  "database": str(data["database"]), "username": str(data["username"]), "password": str(data["password"]),
                  "tls": data.get("tls") in (True, "true")}
        record["account"] = digest(engine, record["host"], record["port"], record["database"], record["username"])
    else:
        raise UserError(f"engine must be one of {', '.join(databases.ENGINES)}")
    try:
        with Remote(ctx, record) as remote:
            tables = len(remote.tables())
    except Exception as e:
        drop_file(ctx, record)
        print("database login failed:", engine, e.__class__.__name__)
        reason = str(e).replace(record.get("password") or "\0", "***").strip().split("\n")[0][:200]
        raise UserError(f"Could not open the database: {reason}")
    token = secrets.token_urlsafe(32)
    ctx.REDIS.set(session_key(ctx, token), json.dumps(record), ex=SESSION_TTL)
    return {"ok": True, "token": token, "engine": engine, "tables": tables, "expires_in": SESSION_TTL}


def import_table(ctx, record, data):
    schema, name = str(data.get("schema") or ""), str(data.get("table") or "")
    limit = number(data, "limit", 1000, 1, MAX_ROWS)
    if not name:
        raise UserError("table is required")
    with Remote(ctx, record) as remote:
        found = [t for t in remote.tables() if t["name"] == name and (not schema or t["schema"] == schema)]
        if len(found) != 1:
            raise UserError(f"Table not found: {name}" if not found else f"More than one schema has the table {name}: send schema")
        names, rows = databases.read_rows(remote.conn, remote.record, found[0], limit + 1)
    truncated, rows = len(rows) > limit, rows[:limit]
    storage.ensure_storage(ctx.POSTGRESQL, ctx.MILVUS)
    storage.replace_table(ctx.POSTGRESQL, ctx.MILVUS, record["account"], found[0], names, rows, truncated)
    return {"ok": True, "schema": found[0]["schema"], "table": name, "rows": len(rows), "truncated": truncated}


def handle(args, ctx):
    data = request_data(args)
    method, action = (args.get("__ow_method") or "GET").upper(), str(data.get("action") or "")
    if method == "POST" and action == "login":
        return login(ctx, data)
    token = request_token(args, data)
    if method == "POST" and action == "logout":
        raw = ctx.REDIS.get(session_key(ctx, token)) if token else None
        if raw:
            drop_file(ctx, json.loads(raw))
            ctx.REDIS.delete(session_key(ctx, token))
        return {"ok": True}
    raw = ctx.REDIS.get(session_key(ctx, token)) if token else None
    if not raw:
        raise UserError("Not signed in or session expired")
    record = json.loads(raw)
    account, pg, m = record["account"], ctx.POSTGRESQL, ctx.MILVUS
    if method == "POST" and action == "tables":
        with Remote(ctx, record) as remote:
            return {"ok": True, "tables": remote.tables()}
    if method == "POST" and action == "import":
        return import_table(ctx, record, data)
    storage.ensure_storage(pg, m)
    schema, table = str(data.get("schema") or ""), str(data.get("table") or "")
    if method == "GET" and table:
        offset = number(data, "offset", 0, 0, MAX_ROWS)
        return {"ok": True, "rows": storage.rows_page(pg, account, schema, table, offset, number(data, "limit", 50, 1, 200))}
    if method == "GET":
        return {"ok": True, "engine": record["engine"], "tables": storage.imported_tables(pg, account)}
    if method == "DELETE":
        storage.delete(pg, m, account, *((schema, table) if table else ()))
        return {"ok": True}
    if method == "POST" and action == "search":
        query = str(data.get("query") or "").strip()
        if not query:
            raise UserError("query is required")
        return {"ok": True, "results": storage.search(m, account, query, number(data, "limit", 5, 1, 20))}
    raise UserError("action must be login, tables, import, search or logout")


def main(args, ctx=None):
    try:
        return handle(args, ctx)
    except UserError as e:
        return {"ok": False, "error": str(e)}
    except Exception as e:
        traceback.print_exc()
        return {"ok": False, "error": f"Database request failed: {e.__class__.__name__}"}
