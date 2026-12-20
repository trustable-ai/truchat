import importlib.util
import io
import pathlib
import types

import pytest

PATH = pathlib.Path(__file__).parents[2] / "packages/v1/docs/docs.py"
spec = importlib.util.spec_from_file_location("docs_action", PATH)
docs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(docs)


class FakeS3:
    def __init__(self):
        self.files = {"docs/a.txt": b"public", "private/payroll.txt": b"secret", "docs-old/b.txt": b"secret"}

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.files[Key]), "ContentType": "text/plain"}


@pytest.fixture
def call():
    tika = types.SimpleNamespace(extract=lambda data, ctype=None: data.decode(), metadata=lambda data, ctype=None: {})
    milvus = types.SimpleNamespace(has_collection=lambda name: True, delete=lambda *a, **k: {}, insert=lambda *a: None)
    ctx = types.SimpleNamespace(S3_CLIENT=FakeS3(), S3_DATA="data", TIKA=tika, MILVUS=milvus)
    return lambda method, **body: docs.main({"__ow_method": method, **body}, ctx)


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
