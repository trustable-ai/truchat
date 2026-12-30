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


# ---------- rows linked by <table>_id columns (questions that need more than one table) ----------

def shop(ctx, account="acc-alice"):
    rows = {
        "customers": ["id: 1; name: Giulia Rossi; city: Milano", "id: 3; name: Priya Shah; city: Pune",
                      "id: 4; name: Tom Becker; city: Berlin"],
        "products": ["id: 1; name: Biscotti al limone; price: 4.5", "id: 11; name: Olive oil; price: 11.9"],
        "orders": ["id: 2; customer_id: 1; product_id: 1; qty: 3", "id: 4; customer_id: 3; product_id: 11; qty: 1",
                   "id: 5; customer_id: 4; product_id: 1; qty: 6"],
    }
    ctx.MILVUS.insert("truchat_db", [
        {"account": account, "source_schema": "", "source_table": table, "kind": "row", "row_no": i,
         "text": f"Table {table}, row {i + 1}. {text}"}
        for table, texts in rows.items() for i, text in enumerate(texts)])


def test_a_question_about_a_product_also_gets_its_orders_and_customers(ctx, alice):
    shop(ctx)
    chat = chat_for(ctx, token=alice, db=True)
    chat.retrieve("Who ordered Biscotti al limone?")
    texts = db_texts(chat)
    assert "Table products, row 1. id: 1; name: Biscotti al limone; price: 4.5" in texts
    # the orders hold only product_id: 1, and the customers only their id
    assert "Table orders, row 1. id: 2; customer_id: 1; product_id: 1; qty: 3" in texts
    assert "Table orders, row 3. id: 5; customer_id: 4; product_id: 1; qty: 6" in texts
    assert "Table customers, row 1. id: 1; name: Giulia Rossi; city: Milano" in texts
    assert "Table customers, row 3. id: 4; name: Tom Becker; city: Berlin" in texts
    # product 11 and its order and customer are not linked to product 1
    assert not any("Olive oil" in t or "product_id: 11" in t or "Priya" in t for t in texts)


def test_a_question_about_a_customer_gets_their_orders_and_the_products(ctx, alice):
    shop(ctx)
    chat = chat_for(ctx, token=alice, db=True)
    chat.retrieve("Priya Shah")
    texts = db_texts(chat)
    assert "Table orders, row 2. id: 4; customer_id: 3; product_id: 11; qty: 1" in texts
    assert "Table products, row 2. id: 11; name: Olive oil; price: 11.9" in texts
    assert not any("Biscotti" in t for t in texts)


def test_linked_rows_never_come_from_another_users_database(ctx, alice):
    shop(ctx)
    ctx.MILVUS.insert("truchat_db", [{"account": "acc-bob", "source_schema": "", "source_table": "orders", "kind": "row",
                                      "row_no": 9, "text": "Table orders, row 10. id: 99; customer_id: 1; product_id: 1; qty: 500"}])
    chat = chat_for(ctx, token=alice, db=True)
    chat.retrieve("Biscotti al limone")
    assert not any("qty: 500" in t for t in db_texts(chat))


def test_ids_that_are_not_plain_are_not_put_in_a_filter(ctx, alice):
    ctx.MILVUS.insert("truchat_db", [{"account": "acc-alice", "source_schema": "", "source_table": "products", "kind": "row",
                                      "row_no": 0, "text": 'Table products, row 1. id: 1" or account like "%; name: Biscotti'}])
    chat = chat_for(ctx, token=alice, db=True)
    chat.retrieve("Biscotti")
    assert len(db_texts(chat)) == 1  # only the row that was found, nothing linked


def test_linked_rows_are_capped(ctx, alice):
    ctx.MILVUS.insert("truchat_db", [{"account": "acc-alice", "source_schema": "", "source_table": "products", "kind": "row",
                                      "row_no": 0, "text": "Table products, row 1. id: 1; name: Biscotti"}] +
                      [{"account": "acc-alice", "source_schema": "", "source_table": "orders", "kind": "row", "row_no": i,
                        "text": f"Table orders, row {i + 1}. id: {i}; product_id: 1"} for i in range(50)])
    db_search = importlib.import_module("db_search")
    chat = chat_for(ctx, token=alice, db=True)
    chat.retrieve("Biscotti")
    assert len(db_texts(chat)) <= 1 + db_search.TOP_RELATED


def test_table_names_to_id_columns():
    db_search = importlib.import_module("db_search")
    assert [db_search.singular(t) for t in ("orders", "categories", "boxes", "branches", "staff")] == \
        ["order", "category", "box", "branch", "staff"]
    assert db_search.plural_forms("category") == {"category", "categorys", "categoryes", "categories"}
    assert db_search.fields("Table t, row 1. id: 7; note: a: b; customer_id: 2") == {"id": "7", "note": "a: b", "customer_id": "2"}
