"""Retrieve rows and table summaries imported by v1/db, only for the signed-in database."""
import json

COLLECTION = "truchat_db"
TOP_ROWS = 6
TOP_TABLES = 3


def account_for(ctx, token):
    """Return the account id of an open v1/db session, or None."""
    store = getattr(ctx, "REDIS", None)
    if store is None or not token:
        return None
    try:
        raw = store.get(f"{ctx.REDIS_PREFIX or ''}db-session:{token}")
        return json.loads(raw).get("account") if raw else None
    except Exception as e:
        print("database session lookup failed:", e)
        return None


def search(milvus, account, query):
    """Same result shape as docs_search.search: summaries of the best tables first, then the best rows."""
    if milvus is None or not account or not query.strip():
        return []

    def find(kind, limit):
        hits = milvus.search(COLLECTION, data=[query], anns_field="sparse", limit=limit, consistency_level="Strong",
                             filter=f'account == "{account}" and kind == "{kind}"',
                             output_fields=["source_schema", "source_table", "row_no", "text"], search_params={"metric_type": "BM25"})
        for h in hits[0]:
            e = h["entity"]
            name = ".".join(p for p in (e["source_schema"], e["source_table"]) if p)
            where = "summary" if kind == "summary" else f"row {e['row_no'] + 1}"
            if h["distance"]:
                yield {"key": f"{name}/{where}", "title": f"Database table {name}, {where}", "text": e["text"], "score": h["distance"]}

    try:
        if not milvus.has_collection(COLLECTION):
            return []
        milvus.load_collection(COLLECTION)
        return [*find("summary", TOP_TABLES), *find("row", TOP_ROWS)]
    except Exception as e:
        print("database search failed:", e)
        return []
