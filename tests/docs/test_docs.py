import base64
import importlib.util
import json
import pathlib
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "packages/v1/docs"))
from fakes import FakeMilvus, FakeRedis, FakeS3  # noqa: E402

spec = importlib.util.spec_from_file_location("docs_action", ROOT / "packages/v1/docs/docs.py")
docs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(docs)
import session  # noqa: E402  (the copy in packages/v1/docs)

FIELDS = ["id", "owner", "doc", "title", "chunk", "text", "sparse"]
LIMITS = {"owner": 64, "doc": 1024, "title": 1024, "text": 8192}


def b64(data):
    return base64.b64encode(data).decode()


@pytest.fixture
def ctx():
    tika = types.SimpleNamespace(extract=lambda data, ctype=None: data.decode(),
                                 metadata=lambda data, ctype=None: json.loads(data) if data.startswith(b"{") else {})
    s3 = FakeS3({"docs/u1/a.txt": b"alice public plan", "private/payroll.txt": b"secret", "docs-old/b.txt": b"secret",
                 "docs/u2/b.txt": b"bob secret plan"})
    return types.SimpleNamespace(S3_CLIENT=s3, S3_DATA="data", TIKA=tika, MILVUS=FakeMilvus(FIELDS, LIMITS),
                                 REDIS=FakeRedis(), REDIS_PREFIX="truchat:")


@pytest.fixture
def alice(ctx):
    return as_user(ctx, 1, "alice")


@pytest.fixture
def bob(ctx):
    return as_user(ctx, 2, "bob")


def as_user(ctx, uid, name):
    token = session.create(ctx, {"id": uid, "username": name})

    def run(method, **body):
        return docs.main({"__ow_method": method, "__ow_headers": {"authorization": f"Bearer {token}"}, **body}, ctx)
    run.files = ctx.S3_CLIENT.files
    run.token = token
    run.ctx = ctx
    return run


def anonymous(ctx, method, **body):
    return docs.main({"__ow_method": method, **body}, ctx)


# ---------- sign-in ----------

@pytest.mark.parametrize("method,body", [("get", {}), ("get", {"key": "docs/u1/a.txt"}), ("post", {"query": "plan"}),
                                         ("post", {"name": "x.txt", "file": b64(b"x")}), ("post", {"key": "docs/u1/a.txt"}),
                                         ("delete", {"key": "docs/u1/a.txt"})])
def test_every_call_needs_a_signed_in_user(ctx, method, body):
    result = anonymous(ctx, method, **body)
    assert result == {"ok": False, "error": "Not signed in or session expired", "status": 401}
    assert "docs/u1/x.txt" not in ctx.S3_CLIENT.files and not ctx.MILVUS.rows


def test_expired_or_made_up_tokens_are_refused(ctx, alice):
    ctx.REDIS.expire_now(f"truchat:user-session:{alice.token}")
    assert alice("get")["status"] == 401
    assert docs.main({"__ow_method": "get", "token": "made-up"}, ctx)["status"] == 401


def test_the_401_reply_is_not_shared_between_calls(ctx):
    anonymous(ctx, "get").pop("status")
    assert anonymous(ctx, "get")["status"] == 401


# ---------- private documents ----------

def test_uploads_go_to_the_users_own_folder(alice):
    result = alice("post", name="plan.txt", file=b64(b"the meal allowance is 43 euros"))
    assert result["ok"] and result["key"] == "docs/u1/plan.txt" and "docs/u1/plan.txt" in alice.files


def test_users_see_only_their_own_documents(alice, bob):
    alice("post", name="plan.txt", file=b64(b"alice plan for the office dog"))
    bob("post", name="plan.txt", file=b64(b"bob plan for the budget"))
    assert [d["key"] for d in alice("get")["documents"]] == ["docs/u1/plan.txt"]
    assert [d["key"] for d in bob("get")["documents"]] == ["docs/u2/plan.txt"]
    assert [r["key"] for r in bob("post", query="dog plan")["results"]] == ["docs/u2/plan.txt"]


def test_users_cannot_read_or_import_another_users_documents(alice, bob):
    alice("post", name="plan.txt", file=b64(b"alice secret"))
    for method in ("get", "post"):
        result = bob(method, key="docs/u1/plan.txt")
        assert not result["ok"] and "alice secret" not in str(result)


def test_users_cannot_delete_another_users_documents(alice, bob):
    alice("post", name="plan.txt", file=b64(b"alice plan"))
    assert not bob("delete", key="docs/u1/plan.txt")["ok"]
    assert [d["key"] for d in alice("get")["documents"]] == ["docs/u1/plan.txt"] and "docs/u1/plan.txt" in alice.files
    assert alice("delete", key="docs/u1/plan.txt")["deleted_chunks"] == 1 and alice("get")["documents"] == []


def test_delete_removes_the_file_too(alice):
    alice("post", name="plan.txt", file=b64(b"alice plan"))
    assert alice("delete", key="docs/u1/plan.txt")["ok"]
    assert "docs/u1/plan.txt" not in alice.files
    result = alice("get", key="docs/u1/plan.txt")
    assert not result["ok"] and "alice plan" not in str(result)


@pytest.mark.parametrize("key", ["private/payroll.txt", "docs/u2/b.txt", "docs/u1/../../private/payroll.txt"])
def test_delete_never_touches_files_outside_the_users_folder(alice, key):
    assert not alice("delete", key=key)["ok"]
    assert {"private/payroll.txt", "docs/u2/b.txt"} <= set(alice.files)


@pytest.mark.parametrize("method", ["get", "post"])
@pytest.mark.parametrize("key", ["private/payroll.txt", "docs-old/b.txt", "docs/u1/../../private/payroll.txt", "/docs/u1/a.txt",
                                 "docs/u1/", "docs/u2/b.txt", "docs/u1/sub/x.txt", "docs/u10/a.txt"])
def test_refuses_the_rest_of_the_bucket(alice, method, key):
    result = alice(method, key=key)
    assert not result["ok"] and "secret" not in str(result)


def test_reads_and_imports_own_documents(alice):
    assert alice("get", key="docs/u1/a.txt")["text"] == "alice public plan"
    assert alice("post", key="docs/u1/a.txt")["ok"]


@pytest.mark.parametrize("name", ["../../etc/x.txt", "..\\x.txt", ".x.txt"])
def test_upload_names_stay_in_the_prefix(name):
    assert docs.safe_name(name) == "x.txt"


# ---------- re-import ----------

def test_reimport_replaces_the_old_chunks(alice):
    alice("post", name="plan.txt", file=b64(b"meal allowance 43 euros"))
    result = alice("post", name="plan.txt", file=b64(b"meal allowance 45 euros"))
    assert result["replaced_chunks"] == 1
    assert [r["text"] for r in alice("post", query="allowance")["results"]] == ["meal allowance 45 euros"]


def test_failed_reimport_keeps_the_previous_version(ctx, alice):
    alice("post", name="plan.txt", file=b64(b"meal allowance 43 euros"))
    ctx.MILVUS.fail_insert = "Milvus is busy"
    assert not alice("post", name="plan.txt", file=b64(b"meal allowance 45 euros"))["ok"]
    ctx.MILVUS.fail_insert = None
    assert [r["text"] for r in alice("post", query="allowance")["results"]] == ["meal allowance 43 euros"]
    assert [d["key"] for d in alice("get")["documents"]] == ["docs/u1/plan.txt"]


def test_long_accented_titles_fit_in_milvus(alice):
    title = "Politica aziendale: " + "è" * 600
    result = alice("post", name="policy.txt", file=b64(json.dumps({"dc:title": title}).encode()))
    assert result["ok"], result
    assert len(result["title"].encode()) <= 1000 and result["title"].startswith("Politica aziendale: è")


# ---------- old collections ----------

def test_collection_from_before_owners_is_replaced(ctx, alice):
    ctx.MILVUS = FakeMilvus(["id", "doc", "title", "chunk", "text", "sparse"])
    ctx.MILVUS.rows = {1: {"id": 1, "doc": "docs/a.txt", "title": "a", "chunk": 0, "text": "someone else's"}}
    assert alice("get")["documents"] == []
    assert ctx.MILVUS.dropped and "owner" in ctx.MILVUS.fields


# ---------- files in parts ----------

def send(call, chunks, upload="0123456789abcdef", **extra):
    return [call("post", name="big.txt", upload=upload, part=i, parts=len(chunks), file=b64(c), **extra)
            for i, c in enumerate(chunks)]


def test_file_in_parts(alice):
    first, second, last = send(alice, [b"one ", b"two ", b"three"])
    assert first == {"ok": True, "received": 1, "parts": 3} and second["received"] == 2
    assert last["ok"] and last["key"] == "docs/u1/big.txt" and alice.files["docs/u1/big.txt"] == b"one two three"
    assert not [k for k in alice.files if k.startswith("uploads/")]


def test_parts_are_kept_per_user(alice, bob):
    alice("post", name="big.txt", upload="0123456789abcdef", part=0, parts=2, file=b64(b"alice "))
    assert "uploads/u1/0123456789abcdef/0" in alice.files
    result = bob("post", name="big.txt", upload="0123456789abcdef", part=1, parts=2, file=b64(b"bob"))
    assert not result["ok"] and "missing" in result["error"] and "docs/u2/big.txt" not in bob.files


def test_abandoned_parts_are_deleted_when_an_upload_starts(alice):
    alice("post", name="big.txt", upload="aaaaaaaaaaaaaaaa", part=0, parts=2, file=b64(b"left behind"))
    alice("post", name="big.txt", upload="bbbbbbbbbbbbbbbb", part=0, parts=2, file=b64(b"recent"))
    alice.ctx.S3_CLIENT.age("uploads/u1/aaaaaaaaaaaaaaaa/0", 7 * 3600)
    alice.ctx.S3_CLIENT.age("docs/u1/a.txt", 30 * 24 * 3600)
    alice("post", name="new.txt", upload="cccccccccccccccc", part=0, parts=2, file=b64(b"new"))
    assert "uploads/u1/aaaaaaaaaaaaaaaa/0" not in alice.files
    assert {"uploads/u1/bbbbbbbbbbbbbbbb/0", "uploads/u1/cccccccccccccccc/0", "docs/u1/a.txt"} <= set(alice.files)


def test_missing_part_and_bad_ids(alice):
    assert "missing" in alice("post", name="x.txt", upload="0123456789abcdef", part=1, parts=2, file="YQ==")["error"]
    assert not send(alice, [b"a", b"b"], upload="../../private/x")[0]["ok"]
    assert not alice("post", name="x.txt", upload="0123456789abcdef", part=5, parts=2, file="YQ==")["ok"]
