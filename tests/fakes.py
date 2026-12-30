"""In-memory stand-ins for Redis, PostgreSQL (truchat_users, truchat_db_*), Milvus and S3, for unit tests.

They follow the real services where the actions depend on them: Milvus filters ("a == x and b >= 1"),
VARCHAR limits counted in bytes, Redis expiry, and a unique username in PostgreSQL.
"""
import datetime
import io
import json
import re
import types


class FakeRedis:
    def __init__(self):
        self.data, self.ttl = {}, {}

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value, ex=None, keepttl=False):
        self.data[key] = str(value)
        if ex:
            self.ttl[key] = ex
        elif not keepttl:
            self.ttl.pop(key, None)

    def hget(self, key, field):
        return self.data.get(key, {}).get(field)

    def hset(self, key, field, value):
        self.data.setdefault(key, {})[field] = str(value)

    def delete(self, *keys):
        for k in keys:
            self.data.pop(k, None)
            self.ttl.pop(k, None)

    def incr(self, key):
        self.data[key] = str(int(self.data.get(key) or 0) + 1)
        return int(self.data[key])

    def expire(self, key, seconds):
        self.ttl[key] = seconds

    def expire_now(self, key):
        """What Redis does when the TTL runs out."""
        self.delete(key)


class FakeUsers:
    """PostgreSQL with the truchat_users table."""

    def __init__(self):
        self.users, self.commits, self.closed = {}, 0, False

    def cursor(self):
        return _UserCursor(self)

    def commit(self):
        self.commits += 1

    def close(self):
        self.closed = True


class _UserCursor:
    def __init__(self, pg):
        self.pg, self.row = pg, None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, sql, params=()):
        sql = " ".join(sql.split())
        if sql.startswith("CREATE TABLE"):
            return
        if sql.startswith("INSERT INTO truchat_users"):
            username, hashed = params
            if username in self.pg.users:
                self.row = None
            else:
                self.pg.users[username] = (len(self.pg.users) + 1, hashed)
                self.row = (self.pg.users[username][0],)
            return
        if sql.startswith("SELECT id, password_hash FROM truchat_users"):
            self.row = self.pg.users.get(params[0])
            return
        raise AssertionError(f"unexpected SQL: {sql}")

    def fetchone(self):
        return self.row


CONDITION = re.compile(r'^(\w+) (==|>=|like) (".*"|-?\d+)$')


def condition(row, part):
    m = CONDITION.match(part.strip())
    assert m, f"filter not understood by the fake: {part}"
    field, op, value = m.groups()
    value = json.loads(value)
    if op == "like":
        pattern = ".*".join(re.escape(p) for p in value.split("%"))
        return re.fullmatch(pattern, str(row.get(field, "")), re.S) is not None
    if op == "==":
        return row.get(field) == value
    return row.get(field, 0) >= value


def matches(row, expr):
    """Conditions joined by "and"; a condition can be "(a or b or ...)", as Milvus filters allow."""
    if not expr:
        return True
    for part in expr.split(" and "):
        part = part.strip()
        if part.startswith("(") and part.endswith(")"):
            if not any(condition(row, p) for p in part[1:-1].split(" or ")):
                return False
        elif not condition(row, part):
            return False
    return True


class FakeMilvus:
    """One collection per name. BM25 is approximated by counting query words in "text"."""

    def __init__(self, fields=None, limits=None):
        self.rows, self.next_id = {}, 1
        self.fields = fields  # None: no collection yet
        self.limits = limits or {}  # VARCHAR max_length in bytes, as Milvus checks it
        self.fail_insert = None
        self.dropped = False

    def has_collection(self, name):
        return self.fields is not None

    def describe_collection(self, name):
        return {"fields": [{"name": f} for f in self.fields]}

    def drop_collection(self, name):
        self.fields, self.rows, self.dropped = None, {}, True

    def create_schema(self, **_):
        fields = []
        schema = types.SimpleNamespace(add_field=lambda name, *a, **k: fields.append((name, k.get("max_length"))),
                                       add_function=lambda *a, **k: None, fields=fields)
        return schema

    def prepare_index_params(self):
        return types.SimpleNamespace(add_index=lambda **_: None)

    def create_collection(self, name, schema=None, index_params=None):
        self.fields = [f for f, _ in schema.fields]
        self.limits = {f: size for f, size in schema.fields if size}

    def load_collection(self, name):
        pass

    def insert(self, name, rows):
        if self.fail_insert:
            raise RuntimeError(self.fail_insert)
        for row in rows:
            for field, size in self.limits.items():
                if len(str(row.get(field, "")).encode()) > size:
                    raise RuntimeError(f"length of varchar field {field} exceeds max length")
        ids = []
        for row in rows:
            self.rows[self.next_id] = {"id": self.next_id, **row}
            ids.append(self.next_id)
            self.next_id += 1
        return {"insert_count": len(ids), "ids": ids}

    def query(self, name, filter="", output_fields=(), limit=16384, **_):
        found = [r for r in self.rows.values() if matches(r, filter)][:limit]
        return [{k: r.get(k) for k in ("id", *output_fields)} for r in found]

    def delete(self, name, filter=None, ids=None):
        gone = [i for i, r in self.rows.items() if (ids is not None and i in ids) or (filter and matches(r, filter))]
        for i in gone:
            del self.rows[i]
        return {"delete_count": len(gone)}

    def search(self, name, data, anns_field="sparse", limit=5, filter="", output_fields=(), **_):
        words = data[0].lower().split()
        scored = []
        for r in self.rows.values():
            if not matches(r, filter):
                continue
            score = sum(r.get("text", "").lower().count(w) for w in words)
            if score:
                scored.append((score, r))
        scored.sort(key=lambda s: -s[0])
        return [[{"distance": s, "entity": {k: r.get(k) for k in output_fields}} for s, r in scored[:limit]]]


class FakeS3:
    """Objects in one bucket. list_objects_v2 returns pages of page_size keys, as S3 does with 1000."""

    def __init__(self, files=None, page_size=1000):
        self.files = dict(files or {})
        self.modified = {k: self.now() for k in self.files}
        self.page_size, self.listings = page_size, 0

    @staticmethod
    def now():
        return datetime.datetime.now(datetime.timezone.utc)

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.files[Key]), "ContentType": "text/plain"}

    def put_object(self, Bucket, Key, Body, **_):
        self.files[Key] = Body
        self.modified[Key] = self.now()

    def delete_object(self, Bucket, Key):
        self.files.pop(Key, None)
        self.modified.pop(Key, None)

    def age(self, key, seconds):
        """Pretend the object was written seconds ago."""
        self.modified[key] = self.now() - datetime.timedelta(seconds=seconds)

    def list_objects_v2(self, Bucket, Prefix="", ContinuationToken=None, **_):
        self.listings += 1
        # the token marks the last key returned, so deleting listed keys does not shift the next page
        keys = sorted(k for k in self.files if k.startswith(Prefix) and k > (ContinuationToken or ""))
        page, more = keys[:self.page_size], len(keys) > self.page_size
        reply = {"KeyCount": len(page), "IsTruncated": more,
                 "Contents": [{"Key": k, "LastModified": self.modified[k], "Size": len(self.files[k])} for k in page]}
        if not page:
            del reply["Contents"]  # as S3 does
        if more:
            reply["NextContinuationToken"] = page[-1]
        return reply


class FakeTables:
    """PostgreSQL with the truchat_db_tables and truchat_db_rows tables of v1/db (storage.py)."""

    def __init__(self):
        self.tables, self.rows, self.commits, self.rollbacks = {}, {}, 0, 0

    def cursor(self):
        return _TablesCursor(self)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


class _TablesCursor:
    def __init__(self, pg):
        self.pg, self.result = pg, []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, sql, params=()):
        sql = " ".join(sql.split())
        if sql.startswith("CREATE TABLE"):
            return
        if sql.startswith("DELETE FROM"):
            target = self.pg.rows if "truchat_db_rows" in sql else self.pg.tables
            for key in [k for k in target if k[:len(params)] == tuple(params)]:
                del target[key]
            return
        if sql.startswith("INSERT INTO truchat_db_tables"):
            account, schema, table, columns, count, truncated = params
            self.pg.tables[(account, schema, table)] = (json.loads(columns), count, truncated, FakeS3.now())
            return
        if sql.startswith("INSERT INTO truchat_db_rows"):
            account, schema, table, row_no, data = params
            self.pg.rows[(account, schema, table, row_no)] = json.loads(data)
            return
        if sql.startswith("SELECT source_schema, source_table, columns"):
            self.result = sorted((s, t, *v) for (a, s, t), v in self.pg.tables.items() if a == params[0])
            return
        if sql.startswith("SELECT data FROM truchat_db_rows"):
            account, schema, table, offset, limit = params
            found = sorted((k[3], v) for k, v in self.pg.rows.items() if k[:3] == (account, schema, table))
            self.result = [(v,) for _, v in found[offset:offset + limit]]
            return
        raise AssertionError(f"unexpected SQL: {sql}")

    def executemany(self, sql, rows):
        for params in rows:
            self.execute(sql, params)

    def fetchall(self):
        return self.result
