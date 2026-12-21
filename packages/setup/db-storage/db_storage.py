"""Idempotent setup: PostgreSQL tables and Milvus collection for imported databases (same as v1/db/storage.py)."""

COLLECTION = "truchat_db"

TABLES = """
CREATE TABLE IF NOT EXISTS truchat_db_tables (
  account text, source_schema text, source_table text, columns jsonb NOT NULL, row_count int NOT NULL,
  truncated boolean NOT NULL, imported_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (account, source_schema, source_table));
CREATE TABLE IF NOT EXISTS truchat_db_rows (
  account text, source_schema text, source_table text, row_no int, data jsonb NOT NULL,
  PRIMARY KEY (account, source_schema, source_table, row_no));"""


def ensure_storage(pg, m):
    """Create the PostgreSQL tables and the Milvus collection when they are missing."""
    with pg.cursor() as cur:
        cur.execute(TABLES)
    pg.commit()
    if m.has_collection(COLLECTION):
        return False
    from pymilvus import DataType, Function, FunctionType
    schema = m.create_schema(auto_id=True)
    schema.add_field("id", DataType.INT64, is_primary=True)
    for name, size in (("account", 64), ("source_schema", 512), ("source_table", 512), ("kind", 16)):
        schema.add_field(name, DataType.VARCHAR, max_length=size)
    schema.add_field("row_no", DataType.INT64)
    schema.add_field("text", DataType.VARCHAR, max_length=8192, enable_analyzer=True)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_function(Function(name="text_bm25", function_type=FunctionType.BM25,
                                 input_field_names=["text"], output_field_names=["sparse"]))
    idx = m.prepare_index_params()
    idx.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
    m.create_collection(COLLECTION, schema=schema, index_params=idx)
    return True


def main(args, ctx=None):
    return {"ok": True, "collection": COLLECTION, "created": ensure_storage(ctx.POSTGRESQL, ctx.MILVUS)}
