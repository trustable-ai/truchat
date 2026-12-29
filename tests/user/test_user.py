import importlib.util
import json
import pathlib
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "packages/v1/user"))
from fakes import FakeRedis, FakeS3, FakeUsers  # noqa: E402

spec = importlib.util.spec_from_file_location("user_action", ROOT / "packages/v1/user/user.py")
user = importlib.util.module_from_spec(spec)
spec.loader.exec_module(user)
import session  # noqa: E402  (the copy in packages/v1/user)


@pytest.fixture
def ctx():
    return types.SimpleNamespace(REDIS=FakeRedis(), REDIS_PREFIX="truchat:", POSTGRESQL=FakeUsers())


def call(ctx, method="POST", token=None, **body):
    args = {"__ow_method": method, **body}
    if token:
        args["__ow_headers"] = {"Authorization": f"Bearer {token}"}
    out = user.main(args, ctx)
    return out["body"], out.get("statusCode", 200)


def test_register_signs_in_and_stores_only_a_bcrypt_hash(ctx):
    body, status = call(ctx, action="register", username="Alice", password="correct horse")
    assert status == 200 and body["ok"] and body["user"] == {"id": 1, "username": "alice"}
    stored = ctx.POSTGRESQL.users["alice"][1]
    assert stored.startswith("$2") and "correct horse" not in stored
    assert call(ctx, "GET", token=body["token"])[0]["user"]["username"] == "alice"


def test_username_taken(ctx):
    call(ctx, action="register", username="alice", password="password-1")
    body, status = call(ctx, action="register", username="ALICE", password="password-2")
    assert status == 409 and not body["ok"]


@pytest.mark.parametrize("name,password", [("al", "long enough"), ("alice smith", "long enough"), ("alice", "short"),
                                           ("alice", "x" * 73)])
def test_invalid_credentials_are_refused(ctx, name, password):
    body, status = call(ctx, action="register", username=name, password=password)
    assert status == 400 and not body["ok"] and not ctx.POSTGRESQL.users


def test_login(ctx):
    call(ctx, action="register", username="alice", password="password-1")
    body, status = call(ctx, action="login", username="alice", password="password-1")
    assert status == 200 and body["token"] and body["expires_in"] == session.SESSION_TTL


@pytest.mark.parametrize("name,password", [("alice", "wrong-password"), ("nobody", "password-1")])
def test_wrong_password_or_user_gets_the_same_answer(ctx, name, password):
    call(ctx, action="register", username="alice", password="password-1")
    body, status = call(ctx, action="login", username=name, password=password)
    assert status == 401 and body == {"ok": False, "error": "Wrong username or password"}


def login_from(ctx, address, username, password):
    out = user.main({"__ow_method": "POST", "__ow_headers": {"X-Forwarded-For": f"{address}, 10.42.0.5"},
                     "action": "login", "username": username, "password": password}, ctx)
    return out["body"], out.get("statusCode", 200)


@pytest.fixture
def no_sleep(monkeypatch):
    slept = []
    monkeypatch.setattr(user.time, "sleep", slept.append)
    return slept


def test_a_caller_guessing_one_password_is_stopped(ctx, no_sleep):
    call(ctx, action="register", username="alice", password="password-1")
    for _ in range(user.MAX_FAILURES):
        login_from(ctx, "203.0.113.9", "alice", "guess")
    assert login_from(ctx, "203.0.113.9", "alice", "password-1")[1] == 429


def test_an_attacker_cannot_lock_the_real_user_out(ctx, no_sleep):
    call(ctx, action="register", username="alice", password="password-1")
    # from many addresses, as an attacker could (or by faking X-Forwarded-For)
    for i in range(3 * user.MAX_FAILURES):
        login_from(ctx, f"203.0.113.{i}", "alice", "guess")
    body, status = login_from(ctx, "198.51.100.7", "alice", "password-1")
    assert status == 200 and body["ok"]
    assert no_sleep and max(no_sleep) <= user.MAX_DELAY  # slowed down, never locked


def test_one_caller_trying_many_usernames_is_stopped(ctx, no_sleep):
    for i in range(user.MAX_CALLER_FAILURES):
        login_from(ctx, "203.0.113.9", f"user{i:03d}", "guess")
    call(ctx, action="register", username="carol", password="password-3")
    assert login_from(ctx, "203.0.113.9", "carol", "password-3")[1] == 429
    assert login_from(ctx, "198.51.100.7", "carol", "password-3")[1] == 200


def test_a_good_sign_in_clears_the_callers_failures(ctx, no_sleep):
    call(ctx, action="register", username="alice", password="password-1")
    for _ in range(user.MAX_FAILURES - 1):
        login_from(ctx, "203.0.113.9", "alice", "guess")
    assert login_from(ctx, "203.0.113.9", "alice", "password-1")[1] == 200
    assert login_from(ctx, "203.0.113.9", "alice", "guess")[1] == 401
    assert login_from(ctx, "203.0.113.9", "alice", "password-1")[1] == 200


def test_session_lives_in_redis_with_a_ttl(ctx):
    token = call(ctx, action="register", username="alice", password="password-1")[0]["token"]
    key = f"truchat:user-session:{token}"
    assert json.loads(ctx.REDIS.data[key]) == {"id": 1, "username": "alice"}
    assert ctx.REDIS.ttl[key] == session.SESSION_TTL


def test_expired_session(ctx):
    token = call(ctx, action="register", username="alice", password="password-1")[0]["token"]
    ctx.REDIS.expire_now(f"truchat:user-session:{token}")
    body, status = call(ctx, "GET", token=token)
    assert status == 401 and not body["ok"]


def test_logout_deletes_the_session(ctx):
    token = call(ctx, action="register", username="alice", password="password-1")[0]["token"]
    assert call(ctx, action="logout", token=token)[0]["ok"]
    assert call(ctx, "GET", token=token)[1] == 401


@pytest.mark.parametrize("token", [None, "", "made-up-token", "x" * 500])
def test_no_or_unknown_token(ctx, token):
    assert call(ctx, "GET", token=token)[1] == 401


def test_token_in_the_body_works_too(ctx):
    token = call(ctx, action="register", username="alice", password="password-1")[0]["token"]
    out = user.main({"__ow_method": "GET", "body": json.dumps({"token": token})}, ctx)
    assert out["body"]["user"]["id"] == 1


def test_browser_cannot_choose_the_user(ctx):
    call(ctx, action="register", username="alice", password="password-1")
    token = call(ctx, action="register", username="bob", password="password-2")[0]["token"]
    body, _ = call(ctx, "GET", token=token, id=1, username="alice")
    assert body["user"] == {"id": 2, "username": "bob"}


def test_logout_ends_the_mailbox_and_database_sessions(ctx):
    alice = call(ctx, action="register", username="alice", password="password-1")[0]["token"]
    bob = call(ctx, action="register", username="bob", password="password-2")[0]["token"]
    for name in ("mail-session:u1", "db-session:u1", "mail-session:u2", "db-session:u2"):
        ctx.REDIS.set(f"truchat:{name}", "{}", ex=3600)
    assert call(ctx, action="logout", token=alice)[0]["ok"]
    assert ctx.REDIS.get("truchat:mail-session:u1") is None and ctx.REDIS.get("truchat:db-session:u1") is None
    # only the user who signs out
    assert ctx.REDIS.get("truchat:mail-session:u2") == "{}" and ctx.REDIS.get("truchat:db-session:u2") == "{}"
    assert call(ctx, "GET", token=bob)[0]["ok"]


@pytest.mark.parametrize("token", [None, "made-up-token"])
def test_logout_of_an_unknown_session_still_works(ctx, token):
    ctx.REDIS.set("truchat:mail-session:u1", "{}")
    assert call(ctx, action="logout", token=token)[0] == {"ok": True}
    assert ctx.REDIS.get("truchat:mail-session:u1") == "{}"


def test_logout_deletes_the_uploaded_sqlite_file(ctx):
    ctx.S3_CLIENT, ctx.S3_DATA = FakeS3({"databases/u1/abc.db": b"SQLite", "databases/u2/def.db": b"SQLite"}), "data"
    token = call(ctx, action="register", username="alice", password="password-1")[0]["token"]
    ctx.REDIS.set("truchat:db-session:u1", json.dumps({"engine": "sqlite", "key": "databases/u1/abc.db"}))
    assert call(ctx, action="logout", token=token)[0]["ok"]
    assert "databases/u1/abc.db" not in ctx.S3_CLIENT.files and "databases/u2/def.db" in ctx.S3_CLIENT.files


@pytest.mark.parametrize("key", ["databases/u2/def.db", "docs/u1/a.txt", "databases/u1/../u2/def.db"])
def test_logout_never_deletes_other_files(ctx, key):
    ctx.S3_CLIENT, ctx.S3_DATA = FakeS3({"databases/u2/def.db": b"x", "docs/u1/a.txt": b"x", "databases/u1/../u2/def.db": b"x"}), "data"
    token = call(ctx, action="register", username="alice", password="password-1")[0]["token"]
    ctx.REDIS.set("truchat:db-session:u1", json.dumps({"engine": "sqlite", "key": key}))
    assert call(ctx, action="logout", token=token)[0]["ok"] and key in ctx.S3_CLIENT.files


def test_logout_works_when_storage_fails(ctx):
    class Broken(FakeS3):
        def delete_object(self, **_):
            raise ConnectionError("S3 is down")
    ctx.S3_CLIENT, ctx.S3_DATA = Broken(), "data"
    token = call(ctx, action="register", username="alice", password="password-1")[0]["token"]
    ctx.REDIS.set("truchat:db-session:u1", json.dumps({"engine": "sqlite", "key": "databases/u1/abc.db"}))
    assert call(ctx, action="logout", token=token)[0]["ok"] and ctx.REDIS.get("truchat:db-session:u1") is None
