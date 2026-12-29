"""v1/db sessions belong to signed-in truchat users; imported tables and uploaded files are private per user."""
import base64
import importlib
import importlib.util
import json
import pathlib
import sqlite3
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "packages/v1/db"))
from fakes import FakeMilvus, FakeRedis, FakeS3, FakeTables  # noqa: E402

db = importlib.import_module("db")
session = importlib.import_module("session")

NOT_SIGNED_IN = {"ok": False, "error": "Not signed in or session expired", "status": 401}


def sqlite_file(path, rows):
    with sqlite3.connect(path) as c:
        c.execute("CREATE TABLE orders (id int, customer text, amount int)")
        c.executemany("INSERT INTO orders VALUES (?, ?, ?)", rows)
    return base64.b64encode(path.read_bytes()).decode()


@pytest.fixture
def shop(tmp_path):
    return sqlite_file(tmp_path / "shop.db", [(1, "Rossi", 120), (2, "Bianchi", 80)])


@pytest.fixture
def ctx():
    return types.SimpleNamespace(S3_CLIENT=FakeS3(), S3_DATA="data", REDIS=FakeRedis(), REDIS_PREFIX="truchat:",
                                 POSTGRESQL=FakeTables(), MILVUS=FakeMilvus())


def as_user(ctx, uid, name):
    token = session.create(ctx, {"id": uid, "username": name})

    def run(method, **body):
        return db.main({"__ow_method": method, "__ow_headers": {"authorization": f"Bearer {token}"}, **body}, ctx)
    run.token = token
    return run


@pytest.fixture
def alice(ctx):
    return as_user(ctx, 1, "alice")


@pytest.fixture
def bob(ctx):
    return as_user(ctx, 2, "bob")


def db_files(ctx):
    return sorted(k for k in ctx.S3_CLIENT.files if k.startswith("databases/"))


# ---------- sign-in ----------

@pytest.mark.parametrize("method,body", [
    ("post", {"action": "login", "engine": "sqlite", "file": "U1FMaXRl"}),
    ("post", {"action": "login", "engine": "postgresql", "host": "db.example.com", "database": "d", "username": "u", "password": "p"}),
    ("post", {"action": "tables"}), ("post", {"action": "import", "table": "orders"}), ("post", {"action": "search", "query": "x"}),
    ("post", {"action": "logout"}), ("get", {}), ("get", {"table": "orders"}), ("delete", {}), ("delete", {"table": "orders"})])
def test_every_call_needs_a_signed_in_user(ctx, shop, method, body):
    if body.get("engine") == "sqlite":
        body = {**body, "file": shop}
    for args in ({}, {"token": "made-up"}, {"__ow_headers": {"authorization": "Bearer made-up"}}):
        assert db.main({"__ow_method": method, **args, **body}, ctx) == NOT_SIGNED_IN
    assert not ctx.S3_CLIENT.files and not [k for k in ctx.REDIS.data if "db-session" in k]


def test_expired_user_session_is_refused(ctx, alice, shop):
    assert alice("post", action="login", engine="sqlite", file=shop)["ok"]
    ctx.REDIS.expire_now(f"truchat:user-session:{alice.token}")
    assert alice("post", action="tables") == NOT_SIGNED_IN


def test_the_401_reply_is_not_shared_between_calls(ctx):
    db.main({"__ow_method": "get"}, ctx).pop("status")
    assert db.main({"__ow_method": "get"}, ctx)["status"] == 401


def test_entry_point_turns_status_into_status_code(monkeypatch):
    # the clients of the services are not needed here (psycopg needs libpq, missing on some machines)
    for name in ("boto3", "botocore", "psycopg"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "botocore.client", types.SimpleNamespace(Config=None))
    spec = importlib.util.spec_from_file_location("db_entry", ROOT / "packages/v1/db/__main__.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    monkeypatch.setattr(entry, "builder", [lambda args, ctx: setattr(ctx, "REDIS", FakeRedis())])
    out = entry.main({"__ow_method": "get"})
    assert out == {"body": {"ok": False, "error": "Not signed in or session expired"}, "statusCode": 401}


# ---------- one database session per user ----------

def test_login_opens_the_users_own_session(ctx, alice, shop):
    reply = alice("post", action="login", engine="sqlite", file=shop)
    assert reply == {"ok": True, "engine": "sqlite", "tables": 1, "expires_in": db.SESSION_TTL}
    record = json.loads(ctx.REDIS.data["truchat:db-session:u1"])
    assert ctx.REDIS.ttl["truchat:db-session:u1"] == db.SESSION_TTL
    assert record["key"].startswith("databases/u1/") and db_files(ctx) == [record["key"]]
    assert alice("post", action="tables")["tables"][0]["name"] == "orders"


def test_no_database_session_no_data(alice):
    for method, body in (("post", {"action": "tables"}), ("get", {}), ("post", {"action": "search", "query": "Rossi"})):
        reply = alice(method, **body)
        assert not reply["ok"] and "database session" in reply["error"]


def test_bob_cannot_use_alices_database_session(alice, bob, shop):
    assert alice("post", action="login", engine="sqlite", file=shop)["ok"]
    assert alice("post", action="import", table="orders")["rows"] == 2
    # bob has no session of his own: alice's is not his, whatever he sends
    for reply in (bob("post", action="tables"), bob("get"), bob("post", action="search", query="Rossi"),
                  bob("post", action="import", table="orders"), bob("delete")):
        assert not reply["ok"] and "Rossi" not in json.dumps(reply)
    assert alice("get")["tables"][0]["rows"] == 2


def test_same_file_different_users_separate_copies(ctx, alice, bob, shop, tmp_path):
    assert alice("post", action="login", engine="sqlite", file=shop)["ok"]
    assert alice("post", action="import", table="orders")["ok"]
    assert bob("post", action="login", engine="sqlite", file=shop)["ok"]
    a, b = (json.loads(ctx.REDIS.data[f"truchat:db-session:u{i}"])["account"] for i in (1, 2))
    assert a != b
    assert bob("get")["tables"] == [] and bob("get", table="orders")["rows"] == []
    assert bob("post", action="search", query="Rossi")["results"] == []
    assert bob("delete")["ok"] and bob("delete", table="orders")["ok"]
    assert [t["name"] for t in alice("get")["tables"]] == ["orders"]
    assert [r["customer"] for r in alice("get", table="orders")["rows"]] == ["Rossi", "Bianchi"]
    assert alice("post", action="search", query="Rossi")["results"]


def test_logout_ends_only_the_users_session_and_deletes_the_file(ctx, alice, bob, shop):
    alice("post", action="login", engine="sqlite", file=shop)
    bob("post", action="login", engine="sqlite", file=shop)
    assert len(db_files(ctx)) == 2
    assert alice("post", action="logout") == {"ok": True}
    assert "truchat:db-session:u1" not in ctx.REDIS.data and db_files(ctx) == [
        json.loads(ctx.REDIS.data["truchat:db-session:u2"])["key"]]
    assert bob("post", action="tables")["ok"]
    assert alice("post", action="logout") == {"ok": True}  # already out: nothing to do


def test_new_login_replaces_the_previous_session(ctx, alice, shop, tmp_path):
    alice("post", action="login", engine="sqlite", file=shop)
    first = db_files(ctx)
    other = sqlite_file(tmp_path / "other.db", [(9, "Verdi", 1)])
    alice("post", action="login", engine="sqlite", file=other)
    assert len(db_files(ctx)) == 1 and db_files(ctx) != first


def test_failed_login_keeps_no_file_and_the_old_session(ctx, alice, shop):
    alice("post", action="login", engine="sqlite", file=shop)
    before = dict(ctx.REDIS.data), db_files(ctx)
    broken = base64.b64encode(b"SQLite format 3\0" + b"x" * 100).decode()
    reply = alice("post", action="login", engine="sqlite", file=broken)
    assert reply == {"ok": False, "error": "Could not open the SQLite file"}
    assert (dict(ctx.REDIS.data), db_files(ctx)) == before


def test_file_in_parts_is_kept_per_user(ctx, alice, bob, shop):
    content = base64.b64decode(shop)
    half = len(content) // 2
    parts = [base64.b64encode(p).decode() for p in (content[:half], content[half:])]
    first = alice("post", action="login", engine="sqlite", upload="0123456789abcdef", part=0, parts=2, file=parts[0])
    assert first == {"ok": True, "received": 1, "parts": 2} and "uploads/u1/0123456789abcdef/0" in ctx.S3_CLIENT.files
    stolen = bob("post", action="login", engine="sqlite", upload="0123456789abcdef", part=1, parts=2, file=parts[1])
    assert not stolen["ok"] and "missing" in stolen["error"] and "truchat:db-session:u2" not in ctx.REDIS.data
    last = alice("post", action="login", engine="sqlite", upload="0123456789abcdef", part=1, parts=2, file=parts[1])
    assert last["ok"] and last["tables"] == 1
    assert not [k for k in ctx.S3_CLIENT.files if k.startswith("uploads/")]


# ---------- old SQLite files ----------

def test_login_and_logout_sweep_stale_sqlite_files(ctx, alice, shop):
    s3 = ctx.S3_CLIENT
    s3.page_size = 2  # several pages: the listing must follow the continuation tokens
    stale = [f"databases/u{i}/old{i}.db" for i in range(5)] + ["databases/legacy.db"]
    fresh = ["databases/u7/live.db", "databases/u8/almost.db"]
    others = ["docs/u1/a.txt", "uploads/u1/x/0", "databases-old/a.db", "databasesX/a.db"]
    for key in stale + fresh + others:
        s3.put_object(Bucket="data", Key=key, Body=b"x")
        s3.age(key, db.SESSION_TTL + 3600)
    for key in fresh:
        s3.age(key, 60)
    s3.age("databases/u8/almost.db", db.SESSION_TTL + 60)  # its session could still be alive for a moment
    assert alice("post", action="login", engine="sqlite", file=shop)["ok"]
    own = json.loads(ctx.REDIS.data["truchat:db-session:u1"])["key"]
    assert db_files(ctx) == sorted(fresh + [own])
    assert all(k in s3.files for k in others) and s3.listings >= 3
    s3.age("databases/u7/live.db", db.SESSION_TTL + 3600)
    assert alice("post", action="logout")["ok"]
    assert db_files(ctx) == ["databases/u8/almost.db"] and all(k in s3.files for k in others)


def test_sweep_problems_do_not_stop_the_login(ctx, alice, shop):
    def broken(**_):
        raise RuntimeError("S3 is slow")
    ctx.S3_CLIENT.list_objects_v2 = broken
    assert alice("post", action="login", engine="sqlite", file=shop)["ok"]


def test_parts_of_a_file_do_not_sweep_every_time(ctx, alice, shop):
    prefixes, listing = [], ctx.S3_CLIENT.list_objects_v2
    ctx.S3_CLIENT.list_objects_v2 = lambda **k: prefixes.append(k.get("Prefix")) or listing(**k)
    alice("post", action="login", engine="sqlite", upload="0123456789abcdef", part=0, parts=3, file=shop)
    alice("post", action="login", engine="sqlite", upload="0123456789abcdef", part=1, parts=3, file=shop)
    # the SQLite sweep waits for the whole file; only the first part looks for abandoned uploads
    assert "databases/" not in prefixes and prefixes == ["uploads/"]
