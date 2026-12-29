"""Chat uses imported databases only from the signed-in user's own v1/db session ("db": true)."""
import importlib
import json
import pathlib
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "packages/v1/chat"))
from fakes import FakeMilvus, FakeRedis  # noqa: E402

import session  # noqa: E402

FIELDS = ["id", "account", "source_schema", "source_table", "kind", "row_no", "text", "sparse"]
EXPIRED = "Your database session has expired: sign in to the database again to use its data.\n\n"


@pytest.fixture
def ctx():
    m = FakeMilvus(FIELDS)
    m.insert("truchat_db", [
        {"account": "acc-alice", "source_schema": "", "source_table": "orders", "kind": "row", "row_no": 0,
         "text": "Table orders, row 1. customer: Rossi; amount: 120"},
        {"account": "acc-bob", "source_schema": "", "source_table": "orders", "kind": "row", "row_no": 0,
         "text": "Table orders, row 1. customer: Rossi; amount: 999"}])
    c = types.SimpleNamespace(MILVUS=m, REDIS=FakeRedis(), REDIS_PREFIX="truchat:")
    c.REDIS.set("truchat:db-session:u1", json.dumps({"engine": "sqlite", "account": "acc-alice"}), ex=60)
    return c


def chat_for(ctx, **args):
    llm = importlib.import_module("llm")
    return llm.LLM({"AI_BASE_URL": "http://127.0.0.1:9/v1", "AI_API_KEY": "x", "AI_CHAT_MODEL": "m", **args}, ctx)


def db_texts(chat):
    return [s["text"] for s in chat.sources if s.get("source") == "db"]


@pytest.fixture
def alice(ctx):
    return session.create(ctx, {"id": 1, "username": "alice"})


@pytest.fixture
def bob(ctx):
    return session.create(ctx, {"id": 2, "username": "bob"})


@pytest.mark.parametrize("flag", [True, "true"])
def test_chat_uses_the_signed_in_users_database(ctx, alice, flag):
    chat = chat_for(ctx, token=alice, db=flag)
    chat.retrieve("Rossi amount")
    assert db_texts(chat) == ["Table orders, row 1. customer: Rossi; amount: 120"]
    assert list(chat.expired()) == []


def test_bob_never_gets_alices_database(ctx, bob):
    chat = chat_for(ctx, token=bob, db=True)
    chat.retrieve("Rossi amount")
    assert db_texts(chat) == [] and EXPIRED in list(chat.expired())


def test_without_the_db_flag_no_database_data(ctx, alice):
    chat = chat_for(ctx, token=alice)
    chat.retrieve("Rossi amount")
    assert db_texts(chat) == [] and list(chat.expired()) == []


def test_without_a_signed_in_user_no_database_data(ctx):
    # the old db_token is not a way in any more, even with a session stored under that token
    ctx.REDIS.set("truchat:db-session:old-db-token", json.dumps({"account": "acc-alice"}))
    for args in ({"db": True}, {"db": True, "db_token": "old-db-token"}, {"db_token": "old-db-token"},
                 {"db": True, "token": "made-up"}):
        chat = chat_for(ctx, **args)
        chat.retrieve("Rossi amount")
        assert db_texts(chat) == [], args


def test_expired_database_session_is_told_once(ctx, alice):
    ctx.REDIS.expire_now("truchat:db-session:u1")
    chat = chat_for(ctx, token=alice, db=True)
    chat.retrieve("Rossi amount")
    assert db_texts(chat) == [] and list(chat.expired()) == [EXPIRED]
