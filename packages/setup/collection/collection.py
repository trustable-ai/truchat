"""Idempotent setup: create the truchat_docs Milvus collection (BM25 full-text search, one owner per document)."""

COLLECTION = "truchat_docs"


def main(args, ctx=None):
    m = ctx.MILVUS
    if m.has_collection(COLLECTION):
        fields = m.describe_collection(COLLECTION).get("fields", [])
        if any(f.get("name") == "owner" for f in fields):
            return {"ok": True, "collection": COLLECTION, "created": False}
        # from before documents had owners: nobody can say whose they are, the files stay in S3
        m.drop_collection(COLLECTION)
    from pymilvus import DataType, Function, FunctionType
    schema = m.create_schema(auto_id=True)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("owner", DataType.VARCHAR, max_length=64)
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
    return {"ok": True, "collection": COLLECTION, "created": True}
