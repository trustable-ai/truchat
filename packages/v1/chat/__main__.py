#--kind python:default
#--web true
#--timeout 600000
#--param AI_API_KEY "$AI_API_KEY"
#--param AI_BASE_URL "$AI_BASE_URL"
#--param AI_CHAT_MODEL "$AI_CHAT_MODEL"
import types, os, chat

builder = []
## build-context ##
#--param MILVUS_HOST "$MILVUS_HOST"
#--param MILVUS_PORT "$MILVUS_PORT"
#--param MILVUS_DB_NAME "$MILVUS_DB_NAME"
#--param MILVUS_TOKEN "$MILVUS_TOKEN"
from pymilvus import MilvusClient
def init_milvus(args, ctx):
  host = args.get('MILVUS_HOST', os.getenv('MILVUS_HOST'))
  port = args.get('MILVUS_PORT', os.getenv('MILVUS_PORT'))
  uri = f"http://{host}:{port}"
  token = args.get("MILVUS_TOKEN", os.getenv("MILVUS_TOKEN"))
  db_name = args.get("MILVUS_DB_NAME", os.getenv("MILVUS_DB_NAME"))
  ctx.MILVUS = MilvusClient(uri=uri, token=token, db_name=db_name, timeout=5)
builder.append(init_milvus)

#--param REDIS_URL "$REDIS_URL"
#--param REDIS_PREFIX "$REDIS_PREFIX"
import redis
def init_redis(args, ctx):
  ctx.REDIS = redis.from_url(args.get("REDIS_URL", os.getenv("REDIS_URL")), decode_responses=True)
  ctx.REDIS_PREFIX = args.get("REDIS_PREFIX", os.getenv("REDIS_PREFIX"))
builder.append(init_redis)

def main(args):
  ctx = types.SimpleNamespace()
  # a service that is down (Milvus, Redis) only turns off what needs it: chat itself keeps answering
  for fn in builder:
    try:
      fn(args, ctx)
    except Exception as e:
      print(f"{fn.__name__} failed, continuing without it:", e)
  return { "body": chat.chat(args, ctx=ctx) }
