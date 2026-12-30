"""Retrieve rows and table summaries imported by v1/db, only for the signed-in user's database session."""
import json
import re

import session

COLLECTION = "truchat_db"
TOP_ROWS = 6
TOP_TABLES = 3


def account_for(ctx, owner):
    """Return the account id of the v1/db session of a signed-in user (owner "u<id>"), or None."""
    store = getattr(ctx, "REDIS", None)
    if store is None or not owner:
        return None
    try:
        raw = store.get(session.redis_key(ctx, f"db-session:{owner}"))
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
                yield {"source": "db", "key": f"{name}/{where}", "title": f"Database table {name}, {where}", "text": e["text"], "score": h["distance"]}

    try:
        if not milvus.has_collection(COLLECTION):
            return []
        milvus.load_collection(COLLECTION)
        rows = list(find("row", TOP_ROWS))
        return [*find("summary", TOP_TABLES), *rows, *related(milvus, account, rows)]
    except Exception as e:
        print("database search failed:", e)
        return []


# ---------- rows of other tables that the found rows point to, or that point to them ----------
# Search matches words, so "who ordered the lemon biscuits?" finds the products row but not the orders rows,
# which hold only product_id: 1. Following the ids joins them: products id 1 <- orders product_id 1 -> customers id 4.
# The naming rule is the common one: a column <name>_id points to the "id" of table <name>, <name>s, <name>es
# or <nam>ies. Only plain ids are followed, so nothing from the rows ever ends up unquoted in a filter.

TOP_RELATED = 12
POINTING_PER_ROW = 8
PLAIN = re.compile(r"^[\w.-]{1,64}$")


def fields(text):
    """'Table orders, row 3. id: 3; product_id: 1' -> {"id": "3", "product_id": "1"}"""
    body = text.split(". ", 1)[1] if ". " in text else ""
    out = {}
    for part in body.split("; "):
        name, sep, value = part.partition(": ")
        if sep and PLAIN.match(name) and name not in out:
            out[name] = value.strip()
    return out


def singular(table):
    t = table.lower()
    if t.endswith("ies"):
        return t[:-3] + "y"
    if t.endswith(("ses", "xes", "ches", "shes")):
        return t[:-2]
    return t[:-1] if t.endswith("s") else t


def plural_forms(name):
    forms = {name, name + "s", name + "es"}
    if name.endswith("y"):
        forms.add(name[:-1] + "ies")
    return forms


def has_field(name, value):
    """A Milvus filter for rows whose text holds 'name: value' as a whole field."""
    return f'(text like "% {name}: {value};%" or text like "% {name}: {value}")'


def related(milvus, account, rows):
    """Rows of other imported tables linked to the found rows by <table>_id columns, best rows first."""
    seen = {r["key"] for r in rows}
    found = []

    def fetch(condition, score, limit):
        for e in milvus.query(COLLECTION, filter=f'account == "{account}" and kind == "row" and {condition}',
                              output_fields=["source_schema", "source_table", "row_no", "text"], limit=limit,
                              consistency_level="Strong"):
            name = ".".join(p for p in (e["source_schema"], e["source_table"]) if p)
            key = f"{name}/row {e['row_no'] + 1}"
            if key not in seen and len(found) < TOP_RELATED:
                seen.add(key)
                found.append({"source": "db", "key": key, "title": f"Database table {name}, row {e['row_no'] + 1} (linked)",
                              "text": e["text"], "score": score})

    def points_to(row):
        """Rows this row's <name>_id columns point to."""
        for column, value in fields(row["text"]).items():
            if column.endswith("_id") and len(column) > 3 and PLAIN.match(value):
                tables = " or ".join(f'source_table == "{t}"' for t in sorted(plural_forms(column[:-3].lower())))
                fetch(f"({tables}) and {has_field('id', value)}", row["score"] * 0.9, 2)

    # 1. rows of other tables that point to a found row (orders -> the product that was found)
    for row in rows:
        table = row["key"].rsplit("/", 1)[0].rsplit(".", 1)[-1]
        value = fields(row["text"]).get("id")
        if value and PLAIN.match(value) and PLAIN.match(table):
            fetch(has_field(singular(table) + "_id", value), row["score"] * 0.9, POINTING_PER_ROW)
    # 2. what the found and the linked rows point to (the customer of each order)
    for row in [*rows, *found]:
        points_to(row)
    return found
