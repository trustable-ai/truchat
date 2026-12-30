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


def test_uploads_module_is_the_same():
    packages = pathlib.Path(__file__).parents[2] / "packages/v1"
    assert (packages / "db/uploads.py").read_text() == (packages / "docs/uploads.py").read_text()
