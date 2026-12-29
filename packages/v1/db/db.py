"""Database import for truchat: remote tables -> PostgreSQL copy and Milvus search.

Every call needs a signed-in truchat user (v1/user): "Authorization: Bearer <token>" or "token" in the JSON.
The user token is the only token: each user has at most one database session, kept in Redis under
db-session:<owner>, and sees only the tables they imported (the account id includes the owner).

POST {"action": "login", "engine": "postgresql|mysql|sqlserver|oracle", "host", "port", "database", "username", "password", "tls"}
POST {"action": "login", "engine": "sqlite", "file": "<base64>"}
     files over 700 KB are sent in parts, with "upload", "part" and "parts": see uploads.py
     opens the user's database session, replacing the previous one; for Oracle, "database" is the service name
POST {"action": "tables"}                                       tables of the remote database
POST {"action": "import", "schema", "table", "limit": 1000}     copy a table; importing it again replaces the copy
POST {"action": "search", "query": "...", "limit": 5}           search the imported rows
POST {"action": "logout"}                                       also deletes an uploaded SQLite file
GET                                                             imported tables
GET ?schema=...&table=...&offset=0&limit=50                     rows of an imported table
DELETE {"schema", "table"}                                      delete one copy, or every copy without "table"

The remote database is only read. Hosts of the cluster itself (Kubernetes pods and services, this machine,
cloud metadata) are refused: see check_host. Uploaded SQLite files live under databases/<owner>/ and are
deleted at logout, or by the sweep at the next login or logout once their session can no longer exist.
"""
import datetime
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
import session
import storage
import uploads

SESSION_TTL = 8 * 3600
# an uploaded SQLite file older than this cannot belong to a live session: each login uploads a new file
SWEEP_AFTER = SESSION_TTL + 600
MAX_ROWS = 5000
SQLITE_PREFIX = "databases/"
NOT_SIGNED_IN = {"ok": False, "error": "Not signed in or session expired", "status": 401}
NO_DB_SESSION = "Not signed in to a database or the database session has expired"
CONNECT_FAILED = "Could not connect to the database: check host, port and credentials"
SQLITE_FAILED = "Could not open the SQLite file"

# Kubernetes / k3s pods and services: the cluster's own databases live there. Office networks stay allowed.
BLOCKED_NETWORKS = tuple(ipaddress.ip_network(n) for n in ("10.42.0.0/16", "10.43.0.0/16", "10.96.0.0/12", "10.244.0.0/16", "0.0.0.0/8"))
BLOCKED_SUFFIXES = (".nuvolaris", ".openserverless", ".cluster.local", ".svc", ".local", ".internal", ".localhost")
CLUSTER_NAMESPACES = ("openserverless", "nuvolaris", "kube-system", "default")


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


def number(data, name, default, low, high):
    try:
        return max(low, min(int(data.get(name) or default), high))
    except (TypeError, ValueError):
        raise UserError(f"{name} must be a number")


def session_key(ctx, owner):
    return session.redis_key(ctx, f"db-session:{owner}")


def blocked_networks(value):
    """Extra blocked ranges, comma-separated CIDRs (DB_BLOCKED_NETWORKS). Invalid entries are ignored."""
    nets = []
    for part in str(value or "").split(","):
        if part.strip():
            try:
                nets.append(ipaddress.ip_network(part.strip(), strict=False))
            except ValueError:
                print("DB_BLOCKED_NETWORKS: ignoring", part.strip())
    return tuple(nets)


def blocked_address(address, extra=()):
    a = ipaddress.ip_address(str(address).split("%")[0])
    if a.version == 6 and a.ipv4_mapped:
        a = a.ipv4_mapped
    if a.is_loopback or a.is_link_local or a.is_unspecified or a.is_multicast:
        return True
    return any(a.version == n.version and a in n for n in (*BLOCKED_NETWORKS, *extra))


def check_host(value, extra=()):
    """The endpoint is public: do not let it reach this machine or the services of the cluster.

    Names of the cluster (<svc>.<namespace>, *.svc, *.cluster.local, ...) are refused, and so is every name
    that resolves into a blocked range, checked on all its addresses. Returns (host, addresses).
    """
    host = str(value or "").strip().lower().rstrip(".")
    if not re.fullmatch(r"[a-z0-9_-]+(\.[a-z0-9_-]+)+", host) or host.endswith(BLOCKED_SUFFIXES) \
            or host.rsplit(".", 1)[-1] in CLUSTER_NAMESPACES:
        raise UserError("Invalid database host")
    try:
        addresses = sorted({i[4][0] for i in socket.getaddrinfo(host, None)}, key=lambda a: (":" in a, a))
    except (OSError, UnicodeError):
        raise UserError("Database host not found")
    if not addresses or any(blocked_address(a, extra) for a in addresses):
        raise UserError("Invalid database host")
    return host, addresses


def digest(*parts):
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:32]


class Remote:
    """An open connection to the remote database of a session."""

    def __init__(self, ctx, record):
        self.ctx, self.record, self.path, self.conn = ctx, dict(record), None, None

    def __enter__(self):
        try:
            if self.record["engine"] != "sqlite":
                # checked again at every connection: the name may resolve elsewhere since the login
                _, addresses = check_host(self.record["host"], getattr(self.ctx, "DB_BLOCKED", ()))
                self.record["address"] = addresses[0]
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


def sweep(ctx, now=None):
    """Delete uploaded SQLite files whose session has surely expired (Redis drops sessions without telling us).

    Only keys under databases/ are looked at. Returns the deleted keys; failures are only logged.
    """
    now = now or datetime.datetime.now(datetime.timezone.utc)
    limit, deleted, token = now - datetime.timedelta(seconds=SWEEP_AFTER), [], None
    try:
        while True:
            page = ctx.S3_CLIENT.list_objects_v2(Bucket=ctx.S3_DATA, Prefix=SQLITE_PREFIX,
                                                 **({"ContinuationToken": token} if token else {}))
            for obj in page.get("Contents") or []:
                key, modified = obj.get("Key") or "", obj.get("LastModified")
                if key.startswith(SQLITE_PREFIX) and modified is not None and modified < limit:
                    ctx.S3_CLIENT.delete_object(Bucket=ctx.S3_DATA, Key=key)
                    deleted.append(key)
            token = page.get("NextContinuationToken")
            if not page.get("IsTruncated") or not token:
                return deleted
    except Exception as e:
        print("sweep of old SQLite files failed:", e.__class__.__name__, e)
        return deleted


def login(ctx, owner, data):
    engine = str(data.get("engine") or "").strip().lower()
    if engine == "sqlite":
        try:
            content, reply = uploads.receive(ctx, data, owner)
        except ValueError as e:
            raise UserError(f"Invalid file: {e}")
        if reply:
            return reply
        if not content.startswith(b"SQLite format 3\0"):
            raise UserError("file must be a SQLite database, in base64")
        # the owner and the content make the account: another user with the same file gets a separate copy
        account = digest(owner, "sqlite", hashlib.sha256(content).hexdigest())
        record = {"engine": engine, "key": f"{SQLITE_PREFIX}{owner}/{secrets.token_hex(16)}.db", "account": account}
        ctx.S3_CLIENT.put_object(Bucket=ctx.S3_DATA, Key=record["key"], Body=content)
    elif engine in databases.PORTS:
        missing = [k for k in ("host", "database", "username", "password") if not data.get(k)]
        if missing:
            raise UserError(f"Missing: {', '.join(missing)}")
        host, _ = check_host(data["host"], getattr(ctx, "DB_BLOCKED", ()))
        record = {"engine": engine, "host": host, "port": number(data, "port", databases.PORTS[engine], 1, 65535),
                  "database": str(data["database"]), "username": str(data["username"]), "password": str(data["password"]),
                  "tls": data.get("tls") in (True, "true")}
        record["account"] = digest(owner, engine, record["host"], record["port"], record["database"], record["username"])
    else:
        raise UserError(f"engine must be one of {', '.join(databases.ENGINES)}")
    sweep(ctx)  # once per login, not for every part of a file
    try:
        with Remote(ctx, record) as remote:
            tables = len(remote.tables())
    except UserError:
        drop_file(ctx, record)
        raise
    except Exception as e:
        drop_file(ctx, record)
        # the details can name internal addresses ('connection to server at "10.42.0.111"'): only the log gets them
        detail = str(e).replace(record.get("password") or "\0", "***").strip().split("\n")[0][:300]
        print("database login failed:", engine, e.__class__.__name__, detail)
        raise UserError(SQLITE_FAILED if engine == "sqlite" else CONNECT_FAILED)
    end_session(ctx, owner)
    record.pop("address", None)
    ctx.REDIS.set(session_key(ctx, owner), json.dumps(record), ex=SESSION_TTL)
    return {"ok": True, "engine": engine, "tables": tables, "expires_in": SESSION_TTL}


def end_session(ctx, owner):
    raw = ctx.REDIS.get(session_key(ctx, owner))
    if raw:
        drop_file(ctx, json.loads(raw))
        ctx.REDIS.delete(session_key(ctx, owner))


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


def handle(args, ctx, owner):
    data = request_data(args)
    method, action = (args.get("__ow_method") or "GET").upper(), str(data.get("action") or "")
    if method == "POST" and action == "login":
        return login(ctx, owner, data)
    if method == "POST" and action == "logout":
        end_session(ctx, owner)
        sweep(ctx)
        return {"ok": True}
    raw = ctx.REDIS.get(session_key(ctx, owner))
    if not raw:
        raise UserError(NO_DB_SESSION)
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
    user = session.current_user(ctx, args, request_data(args))
    if not user:
        return dict(NOT_SIGNED_IN)
    ctx.DB_BLOCKED = blocked_networks(args.get("DB_BLOCKED_NETWORKS") or os.getenv("DB_BLOCKED_NETWORKS"))
    try:
        return handle(args, ctx, session.owner_id(user))
    except UserError as e:
        return {"ok": False, "error": str(e)}
    except Exception as e:
        traceback.print_exc()
        return {"ok": False, "error": f"Database request failed: {e.__class__.__name__}"}
