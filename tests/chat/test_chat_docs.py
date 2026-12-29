import importlib
import importlib.util
import pathlib
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "packages/v1/chat"))
from fakes import FakeMilvus, FakeRedis  # noqa: E402

import docs_search  # noqa: E402
import session  # noqa: E402

FIELDS = ["id", "owner", "doc", "title", "chunk", "text", "sparse"]


@pytest.fixture
def milvus():
    m = FakeMilvus(FIELDS)
    m.insert("truchat_docs", [{"owner": "u1", "doc": "docs/u1/dog.txt", "title": "Dog", "chunk": 0, "text": "the office dog is Biscuit"},
                              {"owner": "u2", "doc": "docs/u2/dog.txt", "title": "Dog", "chunk": 0, "text": "bob's dog is Rex"}])
    return m


def test_search_returns_only_the_owners_documents(milvus):
    assert [r["key"] for r in docs_search.search(milvus, "u1", "dog")] == ["docs/u1/dog.txt"]
    assert [r["key"] for r in docs_search.search(milvus, "u2", "dog")] == ["docs/u2/dog.txt"]


@pytest.mark.parametrize("owner", ["", None])
def test_no_signed_in_user_no_documents(milvus, owner):
    assert docs_search.search(milvus, owner, "dog") == []


def test_milvus_down_means_no_documents():
    assert docs_search.search(None, "u1", "dog") == []


def llm_for(ctx, **args):
    llm = importlib.import_module("llm")
    return llm.LLM({"AI_BASE_URL": "http://127.0.0.1:9/v1", "AI_API_KEY": "x", "AI_CHAT_MODEL": "m", **args}, ctx)


def test_chat_searches_the_signed_in_users_documents(milvus):
    ctx = types.SimpleNamespace(MILVUS=milvus, REDIS=FakeRedis(), REDIS_PREFIX="truchat:")
    token = session.create(ctx, {"id": 2, "username": "bob"})
    chat = llm_for(ctx, token=token)
    chat.retrieve("dog")
    assert [s["key"] for s in chat.sources] == ["docs/u2/dog.txt"]


def test_chat_without_sign_in_uses_no_documents(milvus):
    chat = llm_for(types.SimpleNamespace(MILVUS=milvus, REDIS=FakeRedis(), REDIS_PREFIX="truchat:"))
    chat.retrieve("dog")
    assert chat.sources == []


def test_chat_answers_when_milvus_is_down(monkeypatch):
    spec = importlib.util.spec_from_file_location("chat_entry", ROOT / "packages/v1/chat/__main__.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)

    def down(*a, **k):
        raise ConnectionError("Milvus is down")
    monkeypatch.setattr(entry, "MilvusClient", down)
    out = entry.main({"input": "", "AI_BASE_URL": "http://127.0.0.1:9/v1", "AI_API_KEY": "x", "AI_CHAT_MODEL": "m",
                      "REDIS_URL": "redis://127.0.0.1:9", "REDIS_PREFIX": "truchat:"})
    assert out["body"]["output"].startswith("Welcome to TruGPT")
