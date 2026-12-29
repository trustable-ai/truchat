#--kind python:default
#--web true
import types, os, user

builder = []
## build-context ##
#--param POSTGRES_URL "$POSTGRES_URL"
import psycopg
def init_postgresql(args, ctx):
  dburl = args.get("POSTGRES_URL", os.getenv("POSTGRES_URL"))
  ctx.POSTGRESQL = psycopg.connect(dburl)
builder.append(init_postgresql)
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
    return user.main(args, ctx=ctx)
  except Exception as e:
    import traceback
    traceback.print_exc()
    return {
      "body": {"ok": False, "error": "Server error, try again later"},
      "statusCode": 500
    }
  finally:
    pg = getattr(locals().get("ctx"), "POSTGRESQL", None)
    if pg is not None:
      pg.close()
