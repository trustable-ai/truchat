import datetime
import email.utils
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
            if args[0] == "UID":
                low = int(args[1].split(":")[0])
                found = [u for u in self.messages if u >= low] or [max(self.messages)]
            else:  # SINCE day [BEFORE day], on the day the email arrived
                found = [u for u, msg in self.messages.items() if all(
                    (arrived(msg) >= imap_day(day)) if key == "SINCE" else (arrived(msg) < imap_day(day))
                    for key, day in zip(args[::2], args[1::2]))]
            return "OK", [" ".join(map(str, sorted(found))).encode()]
        if "SIZE" in args[1]:
            return "OK", [f"1 (UID {u} RFC822.SIZE 100)".encode() for u in args[0].split(",")]
        assert "PEEK" in args[1]
        return "OK", [(b"1 (BODY[]", self.messages[int(args[0])].as_bytes()), b")"]

    def logout(self):
        self.state = "LOGOUT"


def imap_day(value):
    return datetime.datetime.strptime(value, "%d-%b-%Y").date()


def arrived(msg):
    return email.utils.parsedate_to_datetime(str(msg["Date"])).date()


def message(subject, text="hello", age=1):
    """An email received "age" days ago."""
    msg = EmailMessage()
    sent = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=age)
    msg["Subject"], msg["From"], msg["Date"] = subject, "Marta <m@example.test>", email.utils.format_datetime(sent)
    msg.set_content(text)
    return msg


def with_attachment(subject, content=b"%PDF", filename="report.pdf", age=1):
    msg = message(subject, age=age)
    msg.add_attachment(content, maintype="application", subtype="pdf", filename=filename)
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


class FlakyTika:
    """Fails while "down", then reads every attachment as "contract text"."""

    def __init__(self, down=True):
        self.down, self.calls, self.timeout = down, 0, None

    def extract(self, data, ctype):
        self.calls += 1
        if self.down:
            raise RuntimeError("Tika is down")
        return "contract text"


def search_uids(app, query):
    return sorted({(r["uid"], r["attachment"]) for r in app.call(action="search", query=query)["results"]})


def sync_state(app):
    key = next(k for k in app.ctx.REDIS.data if k.startswith("p:mail-sync:"))
    return json.loads(app.ctx.REDIS.hget(key, "INBOX"))


def test_failed_attachment_is_read_again_on_the_next_sync(app):
    app.server.messages = {1: with_attachment("contract", age=2), 2: message("plain", "budget")}
    app.ctx.TIKA = FlakyTika()
    login(app)
    first = app.call(action="sync")
    assert [i["uid"] for i in first["imported"]] == [1, 2] and first["remaining"] == 0
    # the email itself is searchable while its attachment waits
    assert search_uids(app, "contract") == [(1, "")]  # no attachment row yet
    app.ctx.TIKA.down = False
    second = app.call(action="sync")
    assert (1, "report.pdf") in search_uids(app, "contract text")
    assert "report.pdf" in first["problems"][0]["error"] and first["pending_attachments"] == 1
    assert second["imported"] == [] and second["problems"] == []
    assert second["retried"] == [{"uid": 1, "subject": "contract", "attachments": ["report.pdf"]}]
    assert second["pending_attachments"] == 0 and sync_state(app)["retry"] == {}
    assert (1, "report.pdf") in search_uids(app, "contract text")
    # the email was replaced, not duplicated
    assert len([r for r in app.ctx.MILVUS.rows.values() if r["uid"] == 1 and r["part"] == ""]) == 1
    calls = app.ctx.TIKA.calls
    app.call(action="sync")
    assert app.ctx.TIKA.calls == calls  # nothing left to read again


def test_attachment_without_time_left_is_read_again(app, monkeypatch):
    app.server.messages = {1: with_attachment("slow")}
    app.ctx.TIKA = FlakyTika(down=False)
    login(app)
    monkeypatch.setattr(mail, "TIME_BUDGET", 0.5)  # less than the second Tika needs
    first = app.call(action="sync")
    assert "no time left" in first["problems"][0]["error"] and app.ctx.TIKA.calls == 0
    monkeypatch.setattr(mail, "TIME_BUDGET", 20)
    second = app.call(action="sync")
    assert (1, "report.pdf") in search_uids(app, "contract text")
    assert first["pending_attachments"] == 1 and second["retried"][0]["attachments"] == ["report.pdf"]


def test_broken_attachment_is_given_up_after_a_few_retries(app):
    app.server.messages = {1: with_attachment("broken")}
    app.ctx.TIKA = FlakyTika()
    login(app)
    results = [app.call(action="sync") for _ in range(mail.MAX_RETRIES + 2)]
    assert app.ctx.TIKA.calls == 1 + mail.MAX_RETRIES
    assert [r["pending_attachments"] for r in results] == [1] * mail.MAX_RETRIES + [0, 0]
    assert "giving up" in results[mail.MAX_RETRIES]["problems"][-1]["error"]
    assert results[-1]["retried"] == [] and results[-1]["problems"] == []
    assert search_uids(app, "broken") == [(1, "")]


def test_retries_leave_room_for_new_emails(app):
    app.server.messages = {u: with_attachment(f"m{u}") for u in (1, 2, 3, 4)}
    app.ctx.TIKA = FlakyTika()
    login(app)
    assert app.call(action="sync", limit=4)["pending_attachments"] == 4
    app.server.messages[5] = message("new")
    result = app.call(action="sync", limit=4)
    assert app.ctx.TIKA.calls == 4 + 2  # two emails read again, and the new one has no attachment
    assert [i["uid"] for i in result["retried"]] == [1, 2] and [i["uid"] for i in result["imported"]] == [5]


def test_the_list_of_emails_to_read_again_is_capped(app, monkeypatch):
    monkeypatch.setattr(mail, "MAX_PENDING", 2)
    app.server.messages = {u: with_attachment(f"m{u}") for u in (1, 2, 3)}
    app.ctx.TIKA = FlakyTika()
    login(app)
    result = app.call(action="sync")
    assert result["pending_attachments"] == 2 and sorted(sync_state(app)["retry"]) == ["1", "2"]
    assert any(p["uid"] == 3 and "will not be read again" in p["error"] for p in result["problems"])
    assert len(result["imported"]) == 3


def mailbox_by_age(app):
    app.server.messages = {1: message("year", "old one", age=300), 2: message("months", "old two", age=60),
                           3: message("week", age=5), 4: message("today", age=0)}


def test_more_days_imports_older_emails(app):
    mailbox_by_age(app)
    login(app)
    first = app.call(action="sync", days=30)
    assert [i["uid"] for i in first["imported"]] == [3, 4] and first["remaining"] == 0
    later = app.call(action="sync", days=365)
    assert [i["uid"] for i in later["imported"]] == [2, 1]  # older emails, newest first
    assert first["since"] == (datetime.date.today() - datetime.timedelta(days=30)).isoformat()
    assert later["remaining"] == 0 and later["backfill"] == 0
    assert later["since"] == (datetime.date.today() - datetime.timedelta(days=365)).isoformat()
    assert search_uids(app, "old") == [(1, ""), (2, "")]
    assert app.call(action="sync", days=365)["imported"] == []
    assert len(app.call("get")["emails"]) == 4


def test_older_emails_come_in_pages_with_the_new_ones(app):
    mailbox_by_age(app)
    login(app)
    app.call(action="sync", days=30)
    page = app.call(action="sync", days=365, limit=1)
    assert [i["uid"] for i in page["imported"]] == [2] and page["remaining"] == 1
    assert page["backfill"] == 1
    app.server.messages[5] = message("new")
    # a smaller window does not stop the older emails asked for before
    page = app.call(action="sync", days=30, limit=2)
    assert [i["uid"] for i in page["imported"]] == [5, 1] and page["remaining"] == 0
    assert app.call(action="sync", days=365)["imported"] == []
    assert "backfill" not in sync_state(app)
    assert len(app.call("get")["emails"]) == 5


def test_fewer_days_imports_nothing_older(app):
    mailbox_by_age(app)
    login(app)
    app.call(action="sync", days=30)
    assert app.call(action="sync", days=7)["imported"] == []


def test_state_without_a_start_date_reads_the_window_again(app):
    """Imports made before the start date was stored: the covered window is unknown."""
    mailbox_by_age(app)
    login(app)
    app.call(action="sync", days=30)
    key = next(k for k in app.ctx.REDIS.data if k.startswith("p:mail-sync:"))
    app.ctx.REDIS.hset(key, "INBOX", json.dumps({"validity": "1", "last_uid": 4}))
    assert [i["uid"] for i in app.call(action="sync", days=365)["imported"]] == [4, 3, 2, 1]
    assert app.call(action="sync", days=365)["imported"] == []
    assert len(app.call("get")["emails"]) == 4


def test_renumbered_mailbox_forgets_older_emails_and_retries(app):
    mailbox_by_age(app)
    app.server.messages[3] = with_attachment("week", age=5)
    app.ctx.TIKA = FlakyTika()
    login(app)
    app.call(action="sync", days=30)
    app.call(action="sync", days=365, limit=1)
    app.server.validity = b"2"
    result = app.call(action="sync", days=30)
    assert [i["uid"] for i in result["imported"]] == [3, 4] and result["retried"] == []
    assert len(app.call("get")["emails"]) == 2


def test_clip_counts_bytes():
    assert len(mail.clip("é" * 700, 1024).encode()) <= 1024
