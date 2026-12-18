import importlib.util
import json
import pathlib
import types
from email.message import EmailMessage

import pytest

PATH = pathlib.Path(__file__).parents[2] / "packages/v1/mail/mail.py"
spec = importlib.util.spec_from_file_location("mail_action", PATH)
mail = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mail)


class FakeRedis(dict):
    def set(self, key, value, **_):
        self[key] = value

    def delete(self, key):
        self.pop(key, None)

    def hget(self, key, field):
        return self.get(key, {}).get(field)

    def hset(self, key, field, value):
        self.setdefault(key, {})[field] = value


class FakeMilvus:
    def __init__(self):
        self.rows, self.deleted = [], []

    def has_collection(self, name):
        return True

    def delete(self, name, filter):
        self.deleted.append(filter)

    def insert(self, name, rows):
        self.rows += rows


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
    server = types.SimpleNamespace(messages={1: message("one"), 2: message("two"), 3: message("three")}, validity=b"1", conns=[])

    def open_imap(*_, **__):
        server.conns.append(FakeImap(server.messages, server.validity))
        return server.conns[-1]

    monkeypatch.setattr(mail.imaplib, "IMAP4_SSL", open_imap)
    ctx = types.SimpleNamespace(REDIS=FakeRedis(), REDIS_PREFIX="p:", MILVUS=FakeMilvus(), TIKA=types.SimpleNamespace())

    def call(method="post", **body):
        return mail.main({"__ow_method": method, **body}, ctx)

    return types.SimpleNamespace(server=server, ctx=ctx, call=call)


def login(app, password="good"):
    return app.call(action="login", host="imap.example.test", username="anna", password=password)


def test_login(app):
    assert login(app, "bad") == {"ok": False, "error": "Invalid credentials"}
    result = login(app)
    assert result["ok"] and "good" not in json.dumps(result)
    assert all(c.state == "LOGOUT" for c in app.server.conns)


@pytest.mark.parametrize("host", ["tika", "imap.example.test:22", "a b.test", "http://"])
def test_bad_hosts(app, host):
    assert not app.call(action="login", host=host, username="a", password="good")["ok"]


def test_everything_needs_a_session(app):
    for method, body in [("get", {}), ("delete", {}), ("post", {"action": "sync"}), ("post", {"action": "search", "query": "x"})]:
        assert app.call(method, token="nope", **body)["error"].startswith("Not signed in")


def test_sync_is_incremental(app):
    token = login(app)["token"]
    first = app.call(action="sync", token=token, limit=2)
    assert [i["uid"] for i in first["imported"]] == [1, 2] and first["remaining"] == 1
    assert [i["uid"] for i in app.call(action="sync", token=token)["imported"]] == [3]
    assert app.call(action="sync", token=token)["imported"] == []
    assert "Subject: one" in app.ctx.MILVUS.rows[0]["text"]


def test_renumbered_mailbox_starts_again(app):
    token = login(app)["token"]
    app.call(action="sync", token=token)
    app.server.validity = b"2"
    assert len(app.call(action="sync", token=token)["imported"]) == 3


def test_forget_allows_a_new_import(app):
    token = login(app)["token"]
    app.call(action="sync", token=token)
    assert app.call("delete", token=token)["ok"]
    assert len(app.call(action="sync", token=token)["imported"]) == 3


def test_bad_attachment_does_not_block_the_email(app):
    msg = message("broken")
    msg.add_attachment(b"x", maintype="application", subtype="pdf", filename="bad.pdf")
    app.server.messages = {1: msg}

    def fail(*_):
        raise RuntimeError("no")

    app.ctx.TIKA.extract = fail
    result = app.call(action="sync", token=login(app)["token"])
    assert len(result["imported"]) == 1 and "bad.pdf" in result["problems"][0]["error"]


def test_failed_index_is_retried(app):
    token = login(app)["token"]
    insert, app.ctx.MILVUS.insert = app.ctx.MILVUS.insert, None
    assert not app.call(action="sync", token=token)["ok"]
    app.ctx.MILVUS.insert = insert
    assert len(app.call(action="sync", token=token)["imported"]) == 3


def test_clip_counts_bytes():
    assert len(mail.clip("é" * 700, 1024).encode()) <= 1024
