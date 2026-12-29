import importlib.util
import json
import pathlib
import sys
import types
from email.message import EmailMessage

import pytest

ROOT = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "packages/v1/mail"))
from fakes import FakeMilvus, FakeRedis  # noqa: E402

spec = importlib.util.spec_from_file_location("mail_action", ROOT / "packages/v1/mail/mail.py")
mail = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mail)
import session  # noqa: E402  (the copy in packages/v1/mail)

FIELDS = ["id", "account", "mailbox", "uid", "part", "subject", "sender", "date", "chunk", "text", "sparse"]
LIMITS = {"account": 64, "mailbox": 512, "part": 512, "subject": 1024, "sender": 512, "date": 64, "text": 8192}
NOT_SIGNED_IN = {"ok": False, "error": "Not signed in or session expired", "status": 401}


class FakeImap:
    """Refuses commands sent in the wrong order, like a real server."""

    def __init__(self, messages, validity=b"1"):
        self.messages, self.validity, self.state = messages, validity, "NONAUTH"

    def login(self, user, password):
        if password != "good":
            raise mail.imaplib.IMAP4.error("AUTHENTICATIONFAILED")
        self.state = "AUTH"

    def select(self, mailbox, readonly=False):
        assert self.state == "AUTH" and readonly
        self.state = "SELECTED"
        return "OK", [b"1"]

    def response(self, code):
        return code, [self.validity]

    def uid(self, command, *args):
        assert self.state == "SELECTED"
        if command == "SEARCH":
            low = int(args[1].split(":")[0]) if args[0] == "UID" else 0
            found = [u for u in self.messages if u >= low] or [max(self.messages)]
            return "OK", [" ".join(map(str, found)).encode()]
        if "SIZE" in args[1]:
            return "OK", [f"1 (UID {u} RFC822.SIZE 100)".encode() for u in args[0].split(",")]
        assert "PEEK" in args[1]
        return "OK", [(b"1 (BODY[]", self.messages[int(args[0])].as_bytes()), b")"]

    def logout(self):
        self.state = "LOGOUT"


def message(subject, text="hello"):
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["Date"] = subject, "Marta <m@example.test>", "Thu, 17 Dec 2026 10:00:00 +0100"
    msg.set_content(text)
    return msg


@pytest.fixture
def app(monkeypatch):
    server = types.SimpleNamespace(messages={1: message("one"), 2: message("two", "budget"), 3: message("three")},
                                   validity=b"1", conns=[])

    def open_imap(*_, **__):
        server.conns.append(FakeImap(server.messages, server.validity))
        return server.conns[-1]

    monkeypatch.setattr(mail.imaplib, "IMAP4_SSL", open_imap)
    ctx = types.SimpleNamespace(REDIS=FakeRedis(), REDIS_PREFIX="p:", MILVUS=FakeMilvus(FIELDS, LIMITS),
                                TIKA=types.SimpleNamespace())
    tokens = {"alice": session.create(ctx, {"id": 1, "username": "alice"}),
              "bob": session.create(ctx, {"id": 2, "username": "bob"})}

    def call(method="post", user="alice", **body):
        args = {"__ow_method": method, **body}
        if user:
            args["__ow_headers"] = {"authorization": f"Bearer {tokens[user]}"}
        return mail.main(args, ctx)

    return types.SimpleNamespace(server=server, ctx=ctx, call=call, tokens=tokens)


def login(app, password="good", user="alice", username="anna"):
    return app.call(action="login", host="imap.example.test", username=username, password=password, user=user)


def test_login(app):
    assert login(app, "bad") == {"ok": False, "error": "Invalid credentials"}
    result = login(app)
    assert result["ok"] and "good" not in json.dumps(result)
    assert "token" not in result  # the truchat token is the only token
    assert all(c.state == "LOGOUT" for c in app.server.conns)


def test_the_mailbox_session_is_stored_under_the_user(app):
    login(app)
    key = "p:mail-session:u1"
    assert json.loads(app.ctx.REDIS.get(key))["username"] == "anna"
    assert app.ctx.REDIS.ttl[key] == mail.SESSION_TTL
    assert app.ctx.REDIS.get("p:mail-session:u2") is None


@pytest.mark.parametrize("host", ["tika", "imap.example.test:22", "a b.test", "http://"])
def test_bad_hosts(app, host):
    assert not app.call(action="login", host=host, username="a", password="good")["ok"]


CALLS = [("get", {}), ("delete", {}), ("post", {"action": "sync"}), ("post", {"action": "search", "query": "x"}),
         ("post", {"action": "login", "host": "imap.example.test", "username": "anna", "password": "good"}),
         ("post", {"action": "logout"})]


@pytest.mark.parametrize("method,body", CALLS)
def test_every_call_needs_a_signed_in_user(app, method, body):
    assert app.call(method, user=None, **body) == NOT_SIGNED_IN
    assert app.call(method, user=None, token="nope", **body) == NOT_SIGNED_IN
    assert app.server.conns == []


def test_not_signed_in_answer_is_a_copy(app):
    first = app.call("get", user=None)
    first.pop("status")
    assert app.call("get", user=None)["status"] == 401


def test_a_mailbox_session_token_is_not_a_user_token(app):
    """The old separate mail token is gone: only a truchat user session opens v1/mail."""
    login(app)
    app.ctx.REDIS.set("p:session:legacy", app.ctx.REDIS.get("p:mail-session:u1"))
    assert app.call("get", user=None, token="legacy") == NOT_SIGNED_IN


def test_entry_point_turns_status_into_status_code(monkeypatch):
    spec = importlib.util.spec_from_file_location("mail_entry", ROOT / "packages/v1/mail/__main__.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    monkeypatch.setattr(entry, "builder", [])
    monkeypatch.setattr(entry.mail, "main", lambda args, ctx=None: dict(NOT_SIGNED_IN))
    assert entry.main({}) == {"body": {"ok": False, "error": "Not signed in or session expired"}, "statusCode": 401}


def test_signed_in_without_a_mailbox(app):
    for method, body in CALLS[:4]:
        result = app.call(method, **body)
        assert not result["ok"] and "status" not in result and "mailbox" in result["error"]


def test_alices_mailbox_session_is_not_usable_by_bob(app):
    login(app, user="alice")
    assert app.call(action="sync", user="alice")["ok"]
    for method, body in CALLS[:4]:
        assert not app.call(method, user="bob", **body)["ok"]


def test_bob_cannot_list_search_or_delete_alices_emails(app):
    login(app, user="alice")
    app.call(action="sync", user="alice")
    login(app, user="bob", username="bruno")  # bob's own mailbox, with nothing imported
    assert len(app.call("get", user="alice")["emails"]) == 3
    assert app.call("get", user="bob")["emails"] == []
    assert app.call(action="search", query="budget", user="bob")["results"] == []
    assert app.call("delete", user="bob")["ok"]
    assert len(app.call("get", user="alice")["emails"]) == 3
    assert [r["uid"] for r in app.call(action="search", query="budget", user="alice")["results"]] == [2]


def test_same_mailbox_for_two_users_gives_two_copies(app):
    login(app, user="alice")
    login(app, user="bob")  # the same IMAP account
    assert len(app.call(action="sync", user="alice")["imported"]) == 3
    # bob's import does not depend on alice's: he gets his own copy of every email
    assert len(app.call(action="sync", user="bob")["imported"]) == 3
    accounts = {r["account"] for r in app.ctx.MILVUS.rows.values()}
    assert len(accounts) == 2
    assert app.call("delete", user="bob")["ok"]
    assert len(app.call("get", user="alice")["emails"]) == 3
    assert app.call("get", user="bob")["emails"] == []


def test_account_id_includes_the_owner():
    assert mail.account_id("u1", "imap.example.test", "anna") != mail.account_id("u2", "imap.example.test", "anna")
    assert mail.account_id("u1", "imap.example.test", "Anna ") == mail.account_id("u1", "imap.example.test", "anna")


def test_logout_ends_only_the_mailbox_session(app):
    login(app)
    assert app.call(action="logout") == {"ok": True}
    assert app.ctx.REDIS.get("p:mail-session:u1") is None
    assert not app.call("get")["ok"]
    assert session.current_user(app.ctx, {"token": app.tokens["alice"]})["username"] == "alice"


def test_expired_user_session_closes_mail(app):
    login(app)
    app.ctx.REDIS.expire_now(f"p:user-session:{app.tokens['alice']}")
    assert app.call("get") == NOT_SIGNED_IN


def test_sync_is_incremental(app):
    login(app)
    first = app.call(action="sync", limit=2)
    assert [i["uid"] for i in first["imported"]] == [1, 2] and first["remaining"] == 1
    assert [i["uid"] for i in app.call(action="sync")["imported"]] == [3]
    assert app.call(action="sync")["imported"] == []
    assert "Subject: one" in app.ctx.MILVUS.rows[1]["text"]


def test_renumbered_mailbox_starts_again(app):
    login(app)
    app.call(action="sync")
    app.server.validity = b"2"
    assert len(app.call(action="sync")["imported"]) == 3
    assert len(app.call("get")["emails"]) == 3


def test_forget_allows_a_new_import(app):
    login(app)
    app.call(action="sync")
    assert app.call("delete")["ok"]
    assert app.call("get")["emails"] == []
    assert len(app.call(action="sync")["imported"]) == 3


def test_bad_attachment_does_not_block_the_email(app):
    msg = message("broken")
    msg.add_attachment(b"x", maintype="application", subtype="pdf", filename="bad.pdf")
    app.server.messages = {1: msg}

    def fail(*_):
        raise RuntimeError("no")

    app.ctx.TIKA.extract = fail
    login(app)
    result = app.call(action="sync")
    assert len(result["imported"]) == 1 and "bad.pdf" in result["problems"][0]["error"]


def test_failed_index_is_retried(app):
    login(app)
    app.ctx.MILVUS.fail_insert = "Milvus is down"
    assert not app.call(action="sync")["ok"]
    app.ctx.MILVUS.fail_insert = None
    assert len(app.call(action="sync")["imported"]) == 3


def test_clip_counts_bytes():
    assert len(mail.clip("é" * 700, 1024).encode()) <= 1024
