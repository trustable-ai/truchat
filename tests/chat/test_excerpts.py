"""Excerpts handed to the model: every source gets its share of the budget, nothing is dropped for being late."""
import pathlib
import re
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "packages/v1/chat"))
from fakes import FakeMilvus, FakeRedis  # noqa: E402

import docs_search  # noqa: E402

BUDGET = docs_search.MAX_CONTEXT_CHARS


def doc(i, size=1000):
    return {"source": "docs", "key": f"docs/u1/policy{i}.pdf", "title": f"Policy {i}", "text": f"policy {i} " + "d" * size}


def row(i):
    return {"source": "db", "key": f"orders/row {i}", "title": f"Database table orders, row {i}",
            "text": f"Table orders, row {i}. customer: Rossi; amount: {i * 10}"}


def summary(size=7600):
    text = "Summary of table orders: 5000 rows in total.\n" + "x" * size
    return {"source": "db", "key": "orders/summary", "title": "Database table orders, summary", "text": text[:size]}


def mail(i, size=1500):
    return {"source": "mail", "key": f"INBOX/{i}", "title": f"Email {i}", "text": f"mail {i} " + "m" * size}


def blocks(message):
    """The excerpt blocks of a context message, each starting with its [number]."""
    body = message.split("say so instead of guessing.\n\n", 1)[1]
    return re.split(r"\n\n(?=\[\d+\] )", body)


def test_database_data_survives_four_document_chunks_and_a_big_summary():
    results = [doc(i) for i in range(4)] + [summary()] + [row(i) for i in range(1, 4)]
    kept = docs_search.excerpts(results)
    message = docs_search.context_message(results)
    assert [r["key"] for r in kept if r["source"] == "docs"] == [f"docs/u1/policy{i}.pdf" for i in range(4)]
    assert [r["key"] for r in kept if r["source"] == "db"] == ["orders/summary", "orders/row 1", "orders/row 2", "orders/row 3"]
    clipped = next(r for r in kept if r["key"] == "orders/summary")
    assert clipped["text"].startswith("Summary of table orders: 5000 rows") and clipped["text"].endswith(docs_search.CLIPPED)
    assert "amount: 30" in message and "Summary of table orders" in message
    assert sum(len(b) for b in blocks(message)) + 2 * (len(blocks(message)) - 1) <= BUDGET


def test_numbers_match_the_sources_the_model_cites():
    results = [doc(i, 3000) for i in range(6)] + [summary()] + [row(i) for i in range(1, 4)]
    kept = docs_search.excerpts(results)
    found = blocks(docs_search.context_message(results))
    assert len(found) == len(kept) < len(results)  # some excerpts were left out...
    for i, (block, source) in enumerate(zip(found, kept), 1):  # ...and the numbers have no gaps
        assert block.startswith(f"[{i}] {source['title']} ({source['key']})\n{source['text']}")
    assert docs_search.excerpts(kept) == kept  # choosing again from the chosen ones changes nothing


def test_a_block_that_does_not_fit_does_not_stop_the_smaller_ones():
    results = [doc(0, 3000), doc(1, 8000), doc(2, 300), doc(3, 300)]
    kept = docs_search.excerpts(results)
    assert [r["key"] for r in kept] == [r["key"] for r in results]
    assert kept[1]["text"].endswith(docs_search.CLIPPED) and kept[2] == results[2] and kept[3] == results[3]


def test_a_source_cannot_crowd_out_the_others():
    results = [doc(i, 2500) for i in range(4)] + [mail(i, 2500) for i in range(4)] + [row(1), row(2)]
    kept = docs_search.excerpts(results)
    kinds = [r["source"] for r in kept]
    assert kinds.count("db") == 2 and kinds.count("mail") >= 1 and kinds.count("docs") >= 1
    message = docs_search.context_message(results)
    assert sum(len(b) for b in blocks(message)) <= BUDGET


def test_what_a_source_does_not_use_goes_to_the_others():
    results = [doc(i, 1800) for i in range(5)] + [row(1)]
    kept = docs_search.excerpts(results)
    assert len(kept) == 6 and not any(r["text"].endswith(docs_search.CLIPPED) for r in kept)


@pytest.mark.parametrize("results", [[], None])
def test_nothing_found_no_message(results):
    assert docs_search.context_message(results) is None and docs_search.excerpts(results) == []


def test_chat_sources_are_the_excerpts_in_the_message():
    import llm
    m = FakeMilvus(["id", "owner", "doc", "title", "chunk", "text", "sparse"])
    m.insert("truchat_docs", [{"owner": "u1", "doc": f"docs/u1/{i}.txt", "title": str(i), "chunk": 0,
                               "text": "budget " + "b" * 4000} for i in range(4)])
    ctx = types.SimpleNamespace(MILVUS=m, REDIS=FakeRedis(), REDIS_PREFIX="truchat:")
    import session
    token = session.create(ctx, {"id": 1, "username": "alice"})
    chat = llm.LLM({"AI_BASE_URL": "http://127.0.0.1:9/v1", "AI_API_KEY": "x", "AI_CHAT_MODEL": "m", "token": token}, ctx)
    chat.retrieve("budget")
    message = chat.messages[-1]["content"]
    assert len(chat.sources) == len(blocks(message)) == 3  # the fourth chunk does not fit, and is not a source
    assert all(f"[{i}] {s['title']} ({s['key']})" in message for i, s in enumerate(chat.sources, 1))
