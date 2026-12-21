"""Document import for truchat: S3 -> Tika -> chunks -> Milvus (BM25 full-text search).

GET                          list imported documents
GET ?key=docs/a.pdf          full text and metadata of one document
POST {"key": "docs/a.pdf"}   import a document already stored in S3 under docs/
POST {"name": "a.pdf", "file": "<base64>"}   upload to S3 under docs/, then import
     files over 700 KB are sent in parts, with "upload", "part" and "parts": see uploads.py
POST {"query": "...", "limit": 5}            search the imported documents
DELETE {"key": "docs/a.pdf"} remove a document from the index (the S3 object stays)
"""
import json
import mimetypes
import re

import uploads

COLLECTION = "truchat_docs"
PREFIX = "docs/"
MAX_CHUNK = 1000
MAX_TEXT = 200000
OVERLAP = 150
GENERIC_TYPES = (None, "", "binary/octet-stream", "application/octet-stream")
PLACEHOLDER_TITLES = ("", "untitled", "untitled document", "document", "microsoft word document")

mimetypes.add_type("application/vnd.openxmlformats-officedocument.wordprocessingml.document", ".docx")
mimetypes.add_type("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", ".xlsx")
mimetypes.add_type("application/vnd.openxmlformats-officedocument.presentationml.presentation", ".pptx")
mimetypes.add_type("message/rfc822", ".eml")


# ---------- request helpers ----------

def request_data(args):
    data = dict(args) if isinstance(args, dict) else {}
    body = data.get("body")
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except Exception:
            body = {}
    merged = dict(body) if isinstance(body, dict) else {}
    merged.update({k: v for k, v in data.items() if k != "body" and not k.startswith("__")})
    return merged


def request_method(args):
    return (args.get("__ow_method") or args.get("method") or "GET").upper()


# ---------- Milvus ----------

def ensure_collection(m):
    """Create the documents collection with BM25 full-text search if it is missing."""
    if m.has_collection(COLLECTION):
        return False
    from pymilvus import DataType, Function, FunctionType
    schema = m.create_schema(auto_id=True)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("doc", DataType.VARCHAR, max_length=1024)
    schema.add_field("title", DataType.VARCHAR, max_length=1024)
    schema.add_field("chunk", DataType.INT64)
    schema.add_field("text", DataType.VARCHAR, max_length=8192, enable_analyzer=True)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_function(Function(name="text_bm25", function_type=FunctionType.BM25,
                                 input_field_names=["text"], output_field_names=["sparse"]))
    idx = m.prepare_index_params()
    idx.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
    m.create_collection(COLLECTION, schema=schema, index_params=idx)
    return True


def quote(value):
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def delete_doc(m, key):
    res = m.delete(COLLECTION, filter=f"doc == {quote(key)}")
    return res.get("delete_count", 0) if isinstance(res, dict) else 0


def list_docs(m):
    m.load_collection(COLLECTION)
    rows = m.query(COLLECTION, filter="chunk == 0", output_fields=["doc", "title"], limit=16384)
    counts = {}
    for r in m.query(COLLECTION, filter="chunk >= 0", output_fields=["doc"], limit=16384):
        counts[r["doc"]] = counts.get(r["doc"], 0) + 1
    return sorted(({"key": r["doc"], "title": r["title"], "chunks": counts.get(r["doc"], 0)} for r in rows),
                  key=lambda d: d["key"])


def search(m, query, limit=5):
    m.load_collection(COLLECTION)
    hits = m.search(COLLECTION, data=[query], anns_field="sparse", limit=limit,
                    output_fields=["doc", "title", "chunk", "text"], search_params={"metric_type": "BM25"})
    return [{"key": h["entity"]["doc"], "title": h["entity"]["title"], "chunk": h["entity"]["chunk"],
             "score": round(h["distance"], 3), "text": h["entity"]["text"]} for h in hits[0]]


# ---------- text ----------

def clean_text(text):
    lines = [" ".join(line.split()) for line in text.splitlines()]
    out = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def chunk_text(text, size=MAX_CHUNK, overlap=OVERLAP):
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + size // 2, end)
            if space > start:
                end = space
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


# ---------- import ----------

def content_type_for(key, stored=None):
    if stored not in GENERIC_TYPES:
        return stored
    return mimetypes.guess_type(key)[0]


def pick_title(meta, key):
    filename = key.rsplit("/", 1)[-1]
    for field in ("dc:title", "title"):
        value = meta.get(field)
        if isinstance(value, list):
            value = value[0] if value else ""
        value = str(value or "").strip()
        if value.lower() not in PLACEHOLDER_TITLES:
            return value[:1000]
    return filename[:1000]


def load_doc(ctx, key):
    """Read a document from the S3 data bucket and extract its text and metadata with Tika."""
    obj = ctx.S3_CLIENT.get_object(Bucket=ctx.S3_DATA, Key=key)
    data = obj["Body"].read()
    ctype = content_type_for(key, obj.get("ContentType"))
    text = clean_text(ctx.TIKA.extract(data, ctype))
    meta = {}
    try:
        meta = ctx.TIKA.metadata(data, ctype)
    except Exception:
        pass
    return obj, data, ctype, text, meta


def document_text(ctx, key):
    obj, data, ctype, text, meta = load_doc(ctx, key)
    return {"ok": True, "key": key, "title": pick_title(meta, key), "type": meta.get("Content-Type") or ctype,
            "size": len(data), "author": meta.get("dc:creator") or "", "pages": meta.get("xmpTPg:NPages"),
            "modified": meta.get("dcterms:modified") or str(obj.get("LastModified") or ""),
            "chars": len(text), "truncated": len(text) > MAX_TEXT, "text": text[:MAX_TEXT]}


def import_doc(ctx, key):
    _, _, ctype, text, meta = load_doc(ctx, key)
    if not text:
        return {"ok": False, "key": key, "error": "no text found in the document"}
    title = pick_title(meta, key)
    chunks = chunk_text(text)
    m = ctx.MILVUS
    ensure_collection(m)
    removed = delete_doc(m, key)
    m.insert(COLLECTION, [{"doc": key, "title": title, "chunk": i, "text": c} for i, c in enumerate(chunks)])
    return {"ok": True, "key": key, "title": title, "type": meta.get("Content-Type") or ctype,
            "chars": len(text), "chunks": len(chunks), "replaced_chunks": removed}


def document_key(value):
    """Only objects under docs/ are documents: the rest of the bucket must stay private."""
    key = str(value or "").strip()
    if not key.startswith(PREFIX) or key == PREFIX or ".." in key.split("/"):
        raise ValueError(f"key must be a document under {PREFIX}")
    return key


def safe_name(name):
    name = name.replace("\\", "/").rsplit("/", 1)[-1].strip().lstrip(".")
    return re.sub(r"[^A-Za-z0-9._ -]", "_", name)[:200]


def main(args, ctx=None):
    data = request_data(args)
    method = request_method(args)
    m = ctx.MILVUS
    try:
        if method == "GET":
            if data.get("key"):
                return document_text(ctx, document_key(data["key"]))
            ensure_collection(m)
            return {"ok": True, "documents": list_docs(m)}

        if method == "DELETE":
            key = str(data.get("key", "")).strip()
            if not key:
                return {"ok": False, "error": "key is required"}
            ensure_collection(m)
            return {"ok": True, "key": key, "deleted_chunks": delete_doc(m, key)}

        if method == "POST":
            if data.get("query"):
                ensure_collection(m)
                limit = max(1, min(int(data.get("limit") or 5), 20))
                return {"ok": True, "results": search(m, str(data["query"]), limit)}
            if data.get("file"):
                name = safe_name(str(data.get("name") or ""))
                if not name:
                    return {"ok": False, "error": "name is required with file"}
                content, reply = uploads.receive(ctx, data)
                if reply:
                    return reply
                key = PREFIX + name
                extra = {}
                ctype = mimetypes.guess_type(name)[0]
                if ctype:
                    extra["ContentType"] = ctype
                ctx.S3_CLIENT.put_object(Bucket=ctx.S3_DATA, Key=key, Body=content, **extra)
                return import_doc(ctx, key)
            if data.get("key"):
                return import_doc(ctx, document_key(data["key"]))
            return {"ok": False, "error": "send key, file+name, or query"}

        return {"ok": False, "error": f"method {method} not supported"}
    except Exception as e:
        return {"ok": False, "error": f"{e.__class__.__name__}: {e}"}
