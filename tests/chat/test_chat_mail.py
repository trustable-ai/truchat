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

import mail_search  # noqa: E402
import session  # noqa: E402

FIELDS = ["id", "account", "mailbox", "uid", "part", "subject", "sender", "date", "chunk", "text", "sparse"]
EXPIRED = "The user's email session has expired"


def row(account, uid, text):
    return {"account": account, "mailbox": "INBOX", "uid": uid, "part": "", "subject": f"mail {uid}",
            "sender": "m@example.test", "date": "2026-12-17T10:00:00+01:00", "chunk": 0, "text": text}


@pytest.fixture
def ctx():
    m = FakeMilvus(FIELDS)
    m.insert("truchat_mail", [row("acc-alice", 1, "the invoice for alice"), row("acc-bob", 2, "the invoice for bob")])
    c = types.SimpleNamespace(MILVUS=m, REDIS=FakeRedis(), REDIS_PREFIX="truchat:")
    c.alice = session.create(c, {"id": 1, "username": "alice"})
    c.bob = session.create(c, {"id": 2, "username": "bob"})
    return c


def connect_mailbox(ctx, owner, account):
    ctx.REDIS.set(f"truchat:mail-session:{owner}", json.dumps({"host": "imap.example.test", "username": "anna",
                                                                "password": "x", "account": account}), ex=3600)


def llm_for(ctx, **args):
    llm = importlib.import_module("llm")
    return llm.LLM({"AI_BASE_URL": "http://127.0.0.1:9/v1", "AI_API_KEY": "x", "AI_CHAT_MODEL": "m", **args}, ctx)


def system_text(chat):
    return " ".join(m["content"] for m in chat.messages if m["role"] == "system")


def test_account_is_found_from_the_owner(ctx):
    connect_mailbox(ctx, "u1", "acc-alice")
    assert mail_search.account_for(ctx, "u1") == "acc-alice"
    assert mail_search.account_for(ctx, "u2") is None
    assert mail_search.account_for(ctx, "") is None


def test_chat_searches_the_signed_in_users_mailbox(ctx):
    connect_mailbox(ctx, "u1", "acc-alice")
    chat = llm_for(ctx, token=ctx.alice, mail=True)
    chat.retrieve("invoice")
    assert [s["key"] for s in chat.sources] == ["INBOX/1"]
    assert EXPIRED not in system_text(chat) and not list(chat.expired())


def test_chat_never_uses_another_users_mailbox(ctx):
    connect_mailbox(ctx, "u1", "acc-alice")
    chat = llm_for(ctx, token=ctx.bob, mail=True)
    chat.retrieve("invoice")
    assert chat.sources == []


def test_mail_true_without_a_mailbox_session_says_it_expired(ctx):
    chat = llm_for(ctx, token=ctx.alice, mail=True)
    chat.retrieve("invoice")
    # told to the user directly, before the answer (see LLM.expired), not left to the model
    assert chat.sources == [] and any("email session has expired" in line for line in chat.expired())


def test_mail_false_without_a_mailbox_session_says_nothing(ctx):
    chat = llm_for(ctx, token=ctx.alice)
    chat.retrieve("invoice")
    assert chat.sources == [] and EXPIRED not in system_text(chat)


@pytest.mark.parametrize("extra", [{}, {"mail": True}, {"token": "nope", "mail": True}])
def test_chat_without_sign_in_uses_no_emails(ctx, extra):
    connect_mailbox(ctx, "u1", "acc-alice")
    connect_mailbox(ctx, "u2", "acc-bob")
    chat = llm_for(ctx, **extra)
    chat.retrieve("invoice")
    assert chat.sources == [] and EXPIRED not in system_text(chat)


def test_an_old_mail_token_opens_nothing(ctx):
    """The separate mail session token of the old v1/mail is not accepted any more."""
    ctx.REDIS.set("truchat:session:old", json.dumps({"account": "acc-alice"}))
    chat = llm_for(ctx, mail_token="old", token=ctx.bob)
    chat.retrieve("invoice")
    assert chat.sources == []
