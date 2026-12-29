"""Idempotent setup: create the truchat_mail Milvus collection (BM25 full-text search)."""

COLLECTION = "truchat_mail"


def ensure_collection(m):
    """Create the emails collection with BM25 full-text search if it is missing."""
    if m.has_collection(COLLECTION):
        return False
    from pymilvus import DataType, Function, FunctionType
    schema = m.create_schema(auto_id=True)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("account", DataType.VARCHAR, max_length=64)
    schema.add_field("mailbox", DataType.VARCHAR, max_length=512)
    schema.add_field("uid", DataType.INT64)
    schema.add_field("part", DataType.VARCHAR, max_length=512)
    schema.add_field("subject", DataType.VARCHAR, max_length=1024)
    schema.add_field("sender", DataType.VARCHAR, max_length=512)
    schema.add_field("date", DataType.VARCHAR, max_length=64)
    schema.add_field("chunk", DataType.INT64)
    schema.add_field("text", DataType.VARCHAR, max_length=8192, enable_analyzer=True)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_function(Function(name="text_bm25", function_type=FunctionType.BM25,
                                 input_field_names=["text"], output_field_names=["sparse"]))
    idx = m.prepare_index_params()
    idx.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
    m.create_collection(COLLECTION, schema=schema, index_params=idx)
    return True


def main(args, ctx=None):
    return {"ok": True, "collection": COLLECTION, "created": ensure_collection(ctx.MILVUS)}
