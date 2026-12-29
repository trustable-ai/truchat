"""Email import for truchat: IMAP -> text and attachments (Tika) -> Milvus (BM25 full-text search).

Every call needs a signed-in truchat user (v1/user): "Authorization: Bearer <token>" or "token" in the JSON.
Without one every call answers 401. There is no separate mail token: the mailbox session belongs to the user,
in Redis under mail-session:<owner>, and v1/user sign-out ends it too.

POST {"action": "login", "host", "username", "password"}   connect the user's mailbox (replaces the previous one)
POST {"action": "sync", "mailbox": "INBOX", "limit": 10, "days": 30}   import the next batch of new emails
POST {"action": "search", "query": "...", "limit": 5}      search the user's imported emails
POST {"action": "logout"}                                  disconnect the mailbox (the imported emails stay)
GET                                                        list the user's imported emails
DELETE                                                     forget every imported email of this user and mailbox

Imported emails are private: their account id is a digest of the owner and the mailbox, so two users signed in
to the same mailbox each get their own copy and never see each other's.
The mailbox is only read: it is opened read-only and emails are never marked as seen.
"""
import datetime
import email
import email.policy
import email.utils
import hashlib
import imaplib
import json
import re
import ssl
import time
import traceback

import session

COLLECTION = "truchat_mail"
SESSION_TTL = 8 * 3600
IMAP_PORT = 993
IMAP_TIMEOUT = 15
TIME_BUDGET = 20
MAX_BATCH = 20
MAX_MESSAGE = 20 * 1024 * 1024
MAX_ATTACHMENTS = 10
MAX_CHUNKS = 200
CHUNK, OVERLAP = 1000, 150
SKIP_TYPES = ("image/", "audio/", "video/", "application/pgp-signature", "application/pkcs7-signature")
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


class UserError(Exception):
    """An error whose message is safe to show to the user."""


# ---------- request and session ----------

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


def mail_session_key(ctx, owner):
    """One mailbox session per signed-in user (v1/user deletes it at sign-out)."""
    return session.redis_key(ctx, f"mail-session:{owner}")


def account_id(owner, host, username):
    """Emails of every user and mailbox share one collection: this id keeps them apart.

    It includes the owner, so two users signed in to the same mailbox never share their imported emails.
    """
    return hashlib.sha256(f"{owner}\n{username.strip().lower()}@{host}".encode()).hexdigest()[:32]


def normalize_host(value):
    host = re.sub(r"^\w+://", "", str(value or "").strip().lower()).strip("/")
    host, _, port = host.partition(":")
    if port and port != str(IMAP_PORT):
        raise UserError(f"Only IMAP over TLS on port {IMAP_PORT} is supported")
    host = {"gmail.com": "imap.gmail.com", "googlemail.com": "imap.gmail.com"}.get(host, host)
    if not re.fullmatch(r"[a-z0-9-]+(\.[a-z0-9-]+)+", host):
        raise UserError("Invalid IMAP host")
    return host


def load_session(ctx, owner):
    raw = ctx.REDIS.get(mail_session_key(ctx, owner))
    if not raw:
        raise UserError("Not signed in to the mailbox or mailbox session expired")
    record = json.loads(raw)
    if not record.get("account"):
        # sessions opened by another login action have no account id yet
        record["host"] = normalize_host(record["host"])
        record["account"] = account_id(owner, record["host"], record["username"])
        ctx.REDIS.set(mail_session_key(ctx, owner), json.dumps(record), keepttl=True)
    return record


def login(ctx, owner, data):
    username, password = str(data.get("username") or "").strip(), str(data.get("password") or "")
    if not (data.get("host") and username and password):
        raise UserError("Host, username and password are required")
    host = normalize_host(data["host"])
    record = {"host": host, "username": username, "password": password, "account": account_id(owner, host, username)}
    close(connect(record))
    ctx.REDIS.set(mail_session_key(ctx, owner), json.dumps(record), ex=SESSION_TTL)
    return {"ok": True, "username": username, "expires_in": SESSION_TTL}


# ---------- IMAP ----------

def tls_context():
    return ssl.create_default_context()


def connect(record):
    conn = imaplib.IMAP4_SSL(record["host"], IMAP_PORT, ssl_context=tls_context(), timeout=IMAP_TIMEOUT)
    try:
        conn.login(record["username"], record["password"])
    except imaplib.IMAP4.abort:
        close(conn)
        raise
    except imaplib.IMAP4.error as e:
        close(conn)
        if "UNAVAILABLE" in str(e).upper():
            raise UserError("The mail server is temporarily unavailable")
        raise UserError("Invalid credentials")
    except Exception:
        close(conn)
        raise
    return conn


def close(conn):
    try:
        conn.logout()
    except Exception:
        pass


def open_mailbox(conn, mailbox):
    """Open a mailbox read-only and return its UIDVALIDITY."""
    if not mailbox or not mailbox.isascii() or not mailbox.isprintable():
        raise UserError("Invalid mailbox name")
    quoted = '"' + mailbox.replace("\\", "\\\\").replace('"', '\\"') + '"'
    status, _ = conn.select(quoted, readonly=True)
    if status != "OK":
        raise UserError(f"Mailbox not found: {mailbox}")
    _, validity = conn.response("UIDVALIDITY")
    return validity[0].decode() if validity and validity[0] else "0"


def find_uids(conn, last_uid, days):
    if last_uid:
        criteria = ("UID", f"{last_uid + 1}:*")
    else:
        day = datetime.date.today() - datetime.timedelta(days=days)
        criteria = ("SINCE", f"{day.day:02d}-{MONTHS[day.month - 1]}-{day.year}")
    status, found = conn.uid("SEARCH", *criteria)
    if status != "OK":
        raise UserError("The mail server refused the search")
    # "n:*" always returns the newest email, even when it is older than n
    return sorted(u for u in map(int, (found[0] or b"").split()) if u > last_uid)


def fetch_sizes(conn, uids):
    sizes = {}
    _, rows = conn.uid("FETCH", ",".join(map(str, uids)), "(UID RFC822.SIZE)")
    for row in rows or []:
        line = row[0] if isinstance(row, tuple) else row
        uid, size = re.search(rb"UID (\d+)", line or b""), re.search(rb"RFC822\.SIZE (\d+)", line or b"")
        if uid and size:
            sizes[int(uid[1])] = int(size[1])
    return sizes


def fetch_message(conn, uid):
    # BODY.PEEK does not mark the email as seen
    _, rows = conn.uid("FETCH", str(uid), "(BODY.PEEK[])")
    raw = next((r[1] for r in rows or [] if isinstance(r, tuple)), None)
    return email.message_from_bytes(raw, policy=email.policy.default) if raw else None


# ---------- email to text ----------

def header(msg, name):
    try:
        return " ".join(str(msg.get(name) or "").split())
    except Exception:
        return ""


def message_date(msg):
    try:
        return email.utils.parsedate_to_datetime(str(msg["date"])).isoformat()
    except Exception:
        return ""


def part_text(part):
    try:
        text = part.get_content()
    except Exception:  # unknown or wrong charset
        text = (part.get_payload(decode=True) or b"").decode("utf-8", "replace")
    if part.get_content_type() == "text/html":
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(text, "html.parser")
        for tag in soup(["script", "style", "head"]):
            tag.decompose()
        text = soup.get_text(" ")
    return text


def body_text(msg):
    part = msg.get_body(preferencelist=("plain", "html"))
    text = part_text(part) if part is not None else ""
    if not text.strip() and part is not None and part.get_content_type() == "text/plain":
        html = msg.get_body(preferencelist=("html",))
        text = part_text(html) if html is not None else ""
    return text


def attachment_bytes(part):
    if part.get_content_type() == "message/rfc822":
        return part.get_payload(0).as_bytes()
    return part.get_payload(decode=True) or b""


def attachment_texts(ctx, msg, deadline):
    """Return ([(name, text)], [problem]). A bad attachment never blocks the email."""
    texts, problems = [], []
    for i, part in enumerate(msg.iter_attachments()):
        ctype = part.get_content_type()
        name = part.get_filename() or f"attachment-{i + 1}"
        if ctype.startswith(SKIP_TYPES):
            continue
        if i >= MAX_ATTACHMENTS:
            problems.append(f"only the first {MAX_ATTACHMENTS} attachments were read")
            break
        remaining = deadline - time.monotonic()
        if remaining < 1:
            problems.append(f"{name}: no time left to read it")
            continue
        try:
            ctx.TIKA.timeout = remaining
            text = ctx.TIKA.extract(attachment_bytes(part), None if ctype == "application/octet-stream" else ctype)
            if text.strip():
                texts.append((name, text))
        except Exception as e:
            problems.append(f"{name}: {e.__class__.__name__}")
    return texts, problems


def chunk_text(text, size=CHUNK, overlap=OVERLAP):
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text) and len(chunks) < MAX_CHUNKS:
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + size // 2, end)
            if space > start:
                end = space
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


# ---------- Milvus ----------

def ensure_collection(m):
    """Create the emails collection with BM25 full-text search if it is missing."""
    if m.has_collection(COLLECTION):
        return
    from pymilvus import DataType, Function, FunctionType
    schema = m.create_schema(auto_id=True)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("account", DataType.VARCHAR, max_length=64)
    schema.add_field("mailbox", DataType.VARCHAR, max_length=512)
    schema.add_field("uid", DataType.INT64)
    schema.add_field("part", DataType.VARCHAR, max_length=512)
    schema.add_field("subject", DataType.VARCHAR, max_length=1024)
    schema.add_field("sender", DataType.VARCHAR, max_length=512)
    schema.add_field("date", DataType.VARCHAR, max_length=64)
    schema.add_field("chunk", DataType.INT64)
    schema.add_field("text", DataType.VARCHAR, max_length=8192, enable_analyzer=True)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_function(Function(name="text_bm25", function_type=FunctionType.BM25,
                                 input_field_names=["text"], output_field_names=["sparse"]))
    idx = m.prepare_index_params()
    idx.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
    m.create_collection(COLLECTION, schema=schema, index_params=idx)


def clip(value, size):
    """Milvus counts VARCHAR length in bytes, not characters."""
    return str(value).encode("utf-8", "replace")[:size].decode("utf-8", "ignore")


def quote(value):
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def index_message(m, record, mailbox, uid, msg, attachments):
    subject = header(msg, "subject") or "(no subject)"
    sender, date = header(msg, "from"), message_date(msg)
    intro = f"Subject: {subject}\nFrom: {sender}\nTo: {header(msg, 'to')}\nDate: {date}\n"
    parts = [("", intro + body_text(msg))]
    parts += [(name, f"Attachment {name} of the email {subject}\n{text}") for name, text in attachments]
    rows = [{"account": record["account"], "mailbox": mailbox, "uid": uid, "part": clip(name, 512),
             "subject": clip(subject, 1024), "sender": clip(sender, 512), "date": clip(date, 64),
             "chunk": i, "text": clip(chunk, 8192)}
            for name, text in parts for i, chunk in enumerate(chunk_text(text))]
    m.delete(COLLECTION, filter=f'account == {quote(record["account"])} and mailbox == {quote(mailbox)} and uid == {uid}')
    m.insert(COLLECTION, rows)


def list_mail(m, account):
    m.load_collection(COLLECTION)
    rows = m.query(COLLECTION, filter=f'account == {quote(account)} and part == "" and chunk == 0', limit=16384,
                   output_fields=["mailbox", "uid", "subject", "sender", "date"], consistency_level="Strong")
    keys = ("mailbox", "uid", "subject", "sender", "date")
    return sorted(({k: r[k] for k in keys} for r in rows), key=lambda r: (r["mailbox"], -r["uid"]))


def search(m, account, query, limit):
    m.load_collection(COLLECTION)
    hits = m.search(COLLECTION, data=[query], anns_field="sparse", limit=limit, filter=f"account == {quote(account)}",
                    output_fields=["mailbox", "uid", "part", "subject", "sender", "date", "text"],
                    search_params={"metric_type": "BM25"})
    return [{**{k: h["entity"][k] for k in ("mailbox", "uid", "subject", "sender", "date", "text")},
             "attachment": h["entity"]["part"], "score": round(h["distance"], 3)} for h in hits[0]]


# ---------- import ----------

def number(data, name, default, low, high):
    try:
        return max(low, min(int(data.get(name) or default), high))
    except (TypeError, ValueError):
        raise UserError(f"{name} must be a number")


def sync_key(ctx, account):
    """One hash per account, mailbox -> last imported uid. The platform does not allow SCAN."""
    return f"{ctx.REDIS_PREFIX or ''}mail-sync:{account}"


def sync(ctx, record, data):
    """Import the next batch of new emails, oldest first. Call it again while "remaining" is not 0."""
    started = time.monotonic()
    deadline = started + TIME_BUDGET
    mailbox = str(data.get("mailbox") or "INBOX").strip()
    limit, days = number(data, "limit", 10, 1, MAX_BATCH), number(data, "days", 30, 1, 3650)
    m, key = ctx.MILVUS, sync_key(ctx, record["account"])
    ensure_collection(m)
    state = json.loads(ctx.REDIS.hget(key, mailbox) or "{}")
    imported, problems = [], []
    conn = connect(record)
    try:
        validity = open_mailbox(conn, mailbox)
        if state and state["validity"] != validity:
            # the server renumbered the mailbox: the stored uids mean nothing now
            m.delete(COLLECTION, filter=f'account == {quote(record["account"])} and mailbox == {quote(mailbox)}')
            state = {}
        uids = find_uids(conn, state.get("last_uid", 0), days)
        batch = uids[:limit]
        sizes = fetch_sizes(conn, batch) if batch else {}
        done = 0
        for uid in batch:
            if done and deadline - time.monotonic() < TIME_BUDGET / 4:
                break
            if sizes.get(uid, 0) > MAX_MESSAGE:
                problems.append({"uid": uid, "error": "email too large, skipped"})
            else:
                msg = fetch_message(conn, uid)
                if msg is not None:  # None: deleted since the search
                    attachments, bad = attachment_texts(ctx, msg, deadline)
                    index_message(m, record, mailbox, uid, msg, attachments)
                    imported.append({"uid": uid, "subject": header(msg, "subject"), "attachments": [n for n, _ in attachments]})
                    problems += [{"uid": uid, "error": p} for p in bad]
            done += 1
            ctx.REDIS.hset(key, mailbox, json.dumps({"validity": validity, "last_uid": uid}))
    finally:
        close(conn)
    return {"ok": True, "mailbox": mailbox, "imported": imported, "remaining": len(uids) - done,
            "problems": problems, "seconds": round(time.monotonic() - started, 1)}


def forget(ctx, record):
    ensure_collection(ctx.MILVUS)
    ctx.MILVUS.delete(COLLECTION, filter=f'account == {quote(record["account"])}')
    ctx.REDIS.delete(sync_key(ctx, record["account"]))
    return {"ok": True}


NOT_SIGNED_IN = {"ok": False, "error": "Not signed in or session expired", "status": 401}


def handle(args, ctx):
    data = request_data(args)
    user = session.current_user(ctx, args, data)
    if not user:
        return dict(NOT_SIGNED_IN)
    owner = session.owner_id(user)
    method = (args.get("__ow_method") or "GET").upper()
    action = str(data.get("action") or "")
    if method == "POST" and action == "login":
        return login(ctx, owner, data)
    if method == "POST" and action == "logout":
        ctx.REDIS.delete(mail_session_key(ctx, owner))
        return {"ok": True}
    record = load_session(ctx, owner)
    if method == "GET":
        ensure_collection(ctx.MILVUS)
        return {"ok": True, "username": record["username"], "emails": list_mail(ctx.MILVUS, record["account"])}
    if method == "DELETE":
        return forget(ctx, record)
    if method == "POST" and action == "sync":
        return sync(ctx, record, data)
    if method == "POST" and action == "search":
        query = str(data.get("query") or "").strip()
        if not query:
            raise UserError("query is required")
        ensure_collection(ctx.MILVUS)
        return {"ok": True, "results": search(ctx.MILVUS, record["account"], query, number(data, "limit", 5, 1, 20))}
    raise UserError("action must be login, sync, search or logout")


def main(args, ctx=None):
    try:
        return handle(args, ctx)
    except UserError as e:
        return {"ok": False, "error": str(e)}
    except TimeoutError:
        return {"ok": False, "error": "IMAP request timed out"}
    except (imaplib.IMAP4.error, OSError) as e:
        print("imap error:", e.__class__.__name__, e)
        return {"ok": False, "error": "IMAP connection failed"}
    except Exception as e:
        traceback.print_exc()
        return {"ok": False, "error": f"Email request failed: {e.__class__.__name__}"}
