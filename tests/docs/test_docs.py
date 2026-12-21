import base64
import importlib.util
import io
import pathlib
import sys
import types

import pytest

PATH = pathlib.Path(__file__).parents[2] / "packages/v1/docs/docs.py"
sys.path.insert(0, str(PATH.parent))
spec = importlib.util.spec_from_file_location("docs_action", PATH)
docs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(docs)


class FakeS3:
    def __init__(self):
        self.files = {"docs/a.txt": b"public", "private/payroll.txt": b"secret", "docs-old/b.txt": b"secret"}

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.files[Key]), "ContentType": "text/plain"}

    def put_object(self, Bucket, Key, Body, **_):
        self.files[Key] = Body

    def delete_object(self, Bucket, Key):
        del self.files[Key]


@pytest.fixture
def call():
    tika = types.SimpleNamespace(extract=lambda data, ctype=None: data.decode(), metadata=lambda data, ctype=None: {})
    milvus = types.SimpleNamespace(has_collection=lambda name: True, delete=lambda *a, **k: {}, insert=lambda *a: None)
    ctx = types.SimpleNamespace(S3_CLIENT=FakeS3(), S3_DATA="data", TIKA=tika, MILVUS=milvus)
    run = lambda method, **body: docs.main({"__ow_method": method, **body}, ctx)
    run.files = ctx.S3_CLIENT.files
    return run


def test_reads_and_imports_documents(call):
    assert call("get", key="docs/a.txt")["text"] == "public"
    assert call("post", key="docs/a.txt")["ok"]


@pytest.mark.parametrize("method", ["get", "post"])
@pytest.mark.parametrize("key", ["private/payroll.txt", "docs-old/b.txt", "docs/../private/payroll.txt", "/docs/a.txt", "docs/"])
def test_refuses_the_rest_of_the_bucket(call, method, key):
    result = call(method, key=key)
    assert not result["ok"] and "secret" not in str(result)


@pytest.mark.parametrize("name", ["../../etc/x.txt", "..\\x.txt", ".x.txt"])
def test_upload_names_stay_in_the_prefix(name):
    assert docs.safe_name(name) == "x.txt"


def send(call, chunks, upload="0123456789abcdef", **extra):
    return [call("post", name="big.txt", upload=upload, part=i, parts=len(chunks), file=base64.b64encode(c).decode(), **extra)
            for i, c in enumerate(chunks)]


def test_file_in_parts(call):
    first, second, last = send(call, [b"one ", b"two ", b"three"])
    assert first == {"ok": True, "received": 1, "parts": 3} and second["received"] == 2
    assert last["ok"] and last["key"] == "docs/big.txt" and call.files["docs/big.txt"] == b"one two three"
    assert not [k for k in call.files if k.startswith("uploads/")]


def test_missing_part_and_bad_ids(call):
    assert "missing" in call("post", name="x.txt", upload="0123456789abcdef", part=1, parts=2, file="YQ==")["error"]
    assert not send(call, [b"a", b"b"], upload="../../private/x")[0]["ok"]
    assert not call("post", name="x.txt", upload="0123456789abcdef", part=5, parts=2, file="YQ==")["ok"]
