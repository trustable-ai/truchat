#--kind python:default
#--web true
# Note: this timeout is 5 minutes - 10 minutes is max allowed
#--timeout 300000
import types, os, mail

builder = []
## build-context ##
#--param TIKA_URL "$TIKA_URL"
import requests
class TikaClient:
  def __init__(self, url, timeout=120):
    self.url = url.rstrip("/")
    self.timeout = timeout
  def _put(self, path, data, accept, content_type):
    headers = {"Accept": accept}
    if content_type:
      headers["Content-Type"] = content_type
    r = requests.put(self.url + path, data=data, headers=headers, timeout=self.timeout)
    r.raise_for_status()
    return r
  def extract(self, data, content_type=None):
    return self._put("/tika", data, "text/plain", content_type).content.decode("utf-8", "replace")
  def metadata(self, data, content_type=None):
    return self._put("/meta", data, "application/json", content_type).json()
  def version(self):
    r = requests.get(self.url + "/version", timeout=10)
    r.raise_for_status()
    return r.text.strip()
def init_tika(args, ctx):
  url = args.get("TIKA_URL") or os.getenv("TIKA_URL") or ""
  if not url.startswith("http"):
    url = "http://tika:9998"
  ctx.TIKA = TikaClient(url)
  ctx.TIKA_URL = url
builder.append(init_tika)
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
  ctx.MILVUS = MilvusClient(uri=uri, token=token, db_name=db_name)
builder.append(init_milvus)
#--param REDIS_URL "$REDIS_URL"
#--param REDIS_PREFIX "$REDIS_PREFIX"
import redis
def init_redis(args, ctx):
  ctx.REDIS = redis.from_url(args.get("REDIS_URL", os.getenv("REDIS_URL")), decode_responses=True)
  ctx.REDIS_PREFIX = args.get("REDIS_PREFIX", os.getenv("REDIS_PREFIX"))
builder.append(init_redis)

def main(args):
  try:
    ctx = types.SimpleNamespace()
    for fn in builder: fn(args, ctx)
    result = mail.main(args, ctx=ctx)
    status = result.pop("status", None) if isinstance(result, dict) else None
    return {"body": result, **({"statusCode": status} if status else {})}
  except Exception as e:
    import traceback
    traceback.print_exc()
    return {
      "body": {"error": str(e) },
      "statusCode": 500
    }
