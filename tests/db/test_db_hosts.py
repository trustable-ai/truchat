"""v1/db must not reach the cluster's own services, and must not tell outsiders internal addresses."""
import base64
import importlib
import ipaddress
import pathlib
import socket
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "packages/v1/db"))
from fakes import FakeMilvus, FakeRedis, FakeS3, FakeTables  # noqa: E402

db = importlib.import_module("db")
databases = importlib.import_module("databases")
session = importlib.import_module("session")

DNS = {
    "db.example.com": ["203.0.113.5"],
    "office-db.acme.lan": ["192.168.1.20"],
    "erp.company.it": ["172.20.0.7", "2001:db8::7"],
    "rebind.example.com": ["203.0.113.9", "10.43.1.1"],  # public name with one address inside the cluster
    "evil.example.com": ["10.43.1.1"],
    "pods.example.com": ["10.42.0.111"],
    "metadata.example.com": ["169.254.169.254"],
    "mapped.example.com": ["::ffff:10.43.1.1"],
    "loop6.example.com": ["::1"],
    "home.example.com": ["127.0.0.1"],
}


@pytest.fixture(autouse=True)
def resolver(monkeypatch):
    """No real DNS in tests: names resolve only as DNS says."""
    def getaddrinfo(host, port, *a, **k):
        try:
            found = [str(ipaddress.ip_address(host))]
        except ValueError:
            if host not in DNS:
                raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
            found = DNS[host]
        return [(socket.AF_INET6 if ":" in a else socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port or 0)) for a in found]
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    return DNS


ALLOWED = ["192.168.1.20", "172.16.5.4", "172.31.255.1", "10.0.0.5", "10.41.255.255", "10.44.0.1", "10.95.255.255",
           "10.112.0.1", "203.0.113.5", "db.example.com", "office-db.acme.lan", "erp.company.it", "DB.Example.com."]

BLOCKED = [
    "10.244.1.5",  # default pod range of kubeadm/flannel clusters
    # Kubernetes / k3s services and pods
    "10.96.0.12", "10.96.0.1", "10.111.255.255", "10.100.3.4", "10.43.0.10", "10.43.200.1", "10.42.0.111",
    # cluster names
    "openserverless-postgres.openserverless", "postgres.nuvolaris", "redis.kube-system", "pg.default", "pg.default.svc",
    "pg.default.svc.cluster.local", "postgres.openserverless.svc.cluster.local", "a.local", "b.internal", "c.localhost",
    # this machine, cloud metadata, special addresses
    "127.0.0.1", "127.8.8.8", "169.254.169.254", "0.0.0.0", "0.1.2.3", "224.0.0.1",
    # public names resolving inside (DNS rebinding style)
    "rebind.example.com", "evil.example.com", "pods.example.com", "metadata.example.com", "mapped.example.com",
    "loop6.example.com", "home.example.com",
    # not host names
    "localhost", "redis", "", "10.0.0.1:22", "a b.com", "http://db.example.com",
]


@pytest.mark.parametrize("host", ALLOWED)
def test_office_and_public_databases_are_allowed(host):
    name, addresses = db.check_host(host)
    assert name == host.lower().rstrip(".") and addresses


@pytest.mark.parametrize("host", BLOCKED)
def test_cluster_hosts_are_refused(host):
    with pytest.raises(db.UserError):
        db.check_host(host)


def test_unknown_names_are_not_found():
    with pytest.raises(db.UserError, match="not found"):
        db.check_host("nowhere.example.com")


def test_more_blocked_networks_can_be_configured():
    extra = db.blocked_networks("192.168.50.0/24, not-a-network, ,fd00::/8")
    assert [str(n) for n in extra] == ["192.168.50.0/24", "fd00::/8"]
    with pytest.raises(db.UserError):
        db.check_host("192.168.50.3", extra)
    assert db.check_host("192.168.1.20", extra)


# ---------- through the action ----------

@pytest.fixture
def ctx():
    return types.SimpleNamespace(S3_CLIENT=FakeS3(), S3_DATA="data", REDIS=FakeRedis(), REDIS_PREFIX="truchat:",
                                 POSTGRESQL=FakeTables(), MILVUS=FakeMilvus())


@pytest.fixture
def alice(ctx):
    token = session.create(ctx, {"id": 1, "username": "alice"})
    return lambda method, **body: db.main({"__ow_method": method, "token": token, **body}, ctx)


def login(alice, host, **extra):
    return alice("post", action="login", engine="postgresql", host=host, database="erp", username="admin",
                 password="S3cret-pw", **extra)


class Conn:
    def close(self):
        pass


@pytest.fixture
def connected(monkeypatch):
    """databases.connect that remembers what it was asked and finds one table."""
    calls = []
    monkeypatch.setattr(databases, "connect", lambda record: calls.append(dict(record)) or Conn())
    monkeypatch.setattr(databases, "list_tables", lambda conn, record: [{"schema": "public", "name": "t", "columns": []}])
    return calls


@pytest.mark.parametrize("host", ["10.96.0.12", "10.43.7.7", "openserverless-postgres.openserverless", "postgres.nuvolaris",
                                  "rebind.example.com"])
def test_login_to_a_cluster_host_never_connects(ctx, alice, connected, host):
    reply = login(alice, host)
    assert reply == {"ok": False, "error": "Invalid database host"} and connected == []
    assert "truchat:db-session:u1" not in ctx.REDIS.data


def test_login_to_an_office_database(ctx, alice, connected):
    assert login(alice, "office-db.acme.lan")["ok"]
    assert connected[0]["host"] == "office-db.acme.lan" and connected[0]["address"] == "192.168.1.20"


def test_configured_networks_apply_to_the_action(alice, connected):
    reply = login(alice, "office-db.acme.lan", DB_BLOCKED_NETWORKS="192.168.1.0/24")
    assert reply == {"ok": False, "error": "Invalid database host"} and connected == []


def test_name_moving_into_the_cluster_after_login_is_refused(alice, connected, resolver):
    assert login(alice, "db.example.com")["ok"]
    resolver["db.example.com"] = ["10.43.1.1"]
    assert alice("post", action="tables") == {"ok": False, "error": "Invalid database host"}
    assert len(connected) == 1


def test_connection_errors_do_not_show_internal_addresses(alice, monkeypatch, capsys):
    def refuse(record):
        raise Exception(f'connection failed: connection to server at "{record["address"]}", port 5432 failed: '
                        f'FATAL: password authentication failed for user "admin" (password {record["password"]})')
    monkeypatch.setattr(databases, "connect", refuse)
    reply = login(alice, "erp.company.it")
    assert reply == {"ok": False, "error": "Could not connect to the database: check host, port and credentials"}
    assert "172.20.0.7" not in str(reply)
    log = capsys.readouterr().out
    assert "172.20.0.7" in log and "S3cret-pw" not in log  # the detail is logged, without the password


class Cursor:
    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, sql):
        pass


def test_connections_go_to_the_checked_address(monkeypatch):
    """The address checked is the one used: a name cannot resolve elsewhere between the check and the connection."""
    seen = {}

    def driver(name):
        def connect(**kwargs):
            seen[name] = kwargs
            return types.SimpleNamespace(cursor=Cursor, read_only=False)
        return types.SimpleNamespace(connect=connect)
    monkeypatch.setitem(sys.modules, "psycopg", driver("psycopg"))
    monkeypatch.setitem(sys.modules, "pymysql", driver("pymysql"))
    record = {"host": "db.example.com", "address": "203.0.113.5", "port": 5432, "database": "d", "username": "u", "password": "p"}
    for tls in (False, True):  # with TLS, PostgreSQL still verifies the certificate against host
        databases.connect({**record, "engine": "postgresql", "tls": tls})
        assert (seen["psycopg"]["host"], seen["psycopg"]["hostaddr"]) == ("db.example.com", "203.0.113.5")
    databases.connect({**record, "engine": "mysql"})
    assert seen["pymysql"]["host"] == "203.0.113.5"


def test_sqlite_errors_say_nothing_of_the_server(alice):
    broken = base64.b64encode(b"SQLite format 3\0" + b"x" * 100).decode()
    assert alice("post", action="login", engine="sqlite", file=broken) == {"ok": False, "error": "Could not open the SQLite file"}
