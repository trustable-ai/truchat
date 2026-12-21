import base64
import datetime
import decimal
import importlib
import pathlib
import sqlite3
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "packages/v1/db"))
databases, storage, db = (importlib.import_module(n) for n in ("databases", "storage", "db"))


@pytest.fixture
def shop(tmp_path):
    path = tmp_path / "shop.db"
    with sqlite3.connect(path) as c:
        c.execute('CREATE TABLE "odd "" name" (id int, name text)')
        c.executemany('INSERT INTO "odd "" name" VALUES (?, ?)', [(1, "a"), (2, None), (3, "c")])
    return {"engine": "sqlite", "path": str(path)}


def test_reads_but_never_writes(shop):
    conn = databases.connect(shop)
    table, = databases.list_tables(conn, shop)
    assert databases.read_rows(conn, shop, table, 2) == (["id", "name"], [[1, "a"], [2, None]])
    with pytest.raises(sqlite3.OperationalError):
        conn.execute('DELETE FROM "odd "" name"')


@pytest.mark.parametrize("engine,quoted", [("mysql", '`a``"]`'), ("sqlserver", '[a`"]]]'), ("oracle", '"a`""]"'), ("postgresql", '"a`""]"')])
def test_names_are_quoted(engine, quoted):
    assert databases.quote_name(engine, 'a`"]') == quoted


@pytest.mark.parametrize("value,expected", [
    (decimal.Decimal("1240.50"), 1240.5), (decimal.Decimal("10"), 10), (decimal.Decimal("NaN"), None), (float("inf"), None),
    (datetime.date(2026, 12, 1), "2026-12-01"), (b"\x00\xff", "AP8="), (b"x" * 100, "<100 bytes>"), (True, True)])
def test_values_become_json(value, expected):
    assert databases.json_value(value) == expected


@pytest.mark.parametrize("host", ["localhost", "redis", "10.0.0.1:22", "127.0.0.1", "169.254.169.254", "a.svc.cluster.local", "db.internal", ""])
def test_internal_hosts_are_refused(host):
    with pytest.raises(db.UserError):
        db.check_host(host)


def test_summary_says_when_rows_are_missing():
    text = storage.summary("orders", ["amount", "city"], [[10, "Forlì"], [30, "Forlì"], [None, "Milano"]], True)
    assert "only the first 3 rows" in text and "sum 40" in text and "Forlì (2)" in text


def test_setup_matches_the_action():
    setup = (pathlib.Path(__file__).parents[2] / "packages/setup/db-storage/db_storage.py").read_text()
    source = pathlib.Path(storage.__file__).read_text()
    assert source[source.index("TABLES = "):source.index("def clip(")].strip() in setup


def test_sqlite_file_lives_as_long_as_the_session(shop):
    import types
    content = pathlib.Path(shop["path"]).read_bytes()
    files, sessions = {}, {}

    class S3:
        put_object = staticmethod(lambda Bucket, Key, Body: files.__setitem__(Key, Body))
        delete_object = staticmethod(lambda Bucket, Key: files.pop(Key))
        get_object = staticmethod(lambda Bucket, Key: {"Body": types.SimpleNamespace(read=lambda: files[Key])})

    redis = types.SimpleNamespace(get=sessions.get, set=lambda k, v, ex: sessions.__setitem__(k, v), delete=sessions.pop)
    ctx = types.SimpleNamespace(S3_CLIENT=S3, S3_DATA="d", REDIS=redis, REDIS_PREFIX="", POSTGRESQL=None, MILVUS=None)
    call = lambda **b: db.main({"__ow_method": "post", **b}, ctx)
    half = len(content) // 2
    parts = [base64.b64encode(p).decode() for p in (content[:half], content[half:])]
    replies = [call(action="login", engine="sqlite", upload="0123456789abcdef", part=i, parts=2, file=p) for i, p in enumerate(parts)]
    assert replies[0]["received"] == 1 and "token" not in replies[0]
    assert replies[1]["tables"] == 1 and len(files) == 1
    assert call(action="logout", token=replies[1]["token"])["ok"] and not files and not sessions
    broken = base64.b64encode(b"SQLite format 3\0" + b"x" * 100).decode()
    assert not call(action="login", engine="sqlite", file=broken)["ok"] and not files


def test_uploads_module_is_the_same():
    packages = pathlib.Path(__file__).parents[2] / "packages/v1"
    assert (packages / "db/uploads.py").read_text() == (packages / "docs/uploads.py").read_text()
