"""Files sent in parts: the platform refuses requests over 1 MB.

Each request carries "upload" (a random id chosen by the browser), "part" (from 0), "parts" and "file"
(base64 of that part). Parts are sent in order; the last one returns the whole content.
"""
import base64
import datetime
import re

PREFIX = "uploads/"
MAX_PARTS = 100
# parts of an upload that was never finished (closed tab, lost connection) are deleted after this
ABANDONED_AFTER = 6 * 3600


def sweep(ctx, now=None):
    """Delete parts under uploads/ older than ABANDONED_AFTER. Run when an upload starts; failures are only logged."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    limit, deleted, token = now - datetime.timedelta(seconds=ABANDONED_AFTER), [], None
    try:
        while True:
            page = ctx.S3_CLIENT.list_objects_v2(Bucket=ctx.S3_DATA, Prefix=PREFIX,
                                                 **({"ContinuationToken": token} if token else {}))
            for obj in page.get("Contents") or []:
                key, modified = obj.get("Key") or "", obj.get("LastModified")
                if key.startswith(PREFIX) and modified is not None and modified < limit:
                    ctx.S3_CLIENT.delete_object(Bucket=ctx.S3_DATA, Key=key)
                    deleted.append(key)
            token = page.get("NextContinuationToken")
            if not page.get("IsTruncated") or not token:
                return deleted
    except Exception as e:
        print("sweep of abandoned uploads failed:", e.__class__.__name__, e)
        return deleted


def receive(ctx, data, owner=""):
    """Return (content, None) when the file is complete, or (None, reply) while parts are missing.

    Parts are kept under the owner's own folder, so one user cannot add parts to another user's upload.
    """
    chunk = base64.b64decode(str(data.get("file") or ""), validate=True)
    if not data.get("upload"):
        return chunk, None
    upload = str(data["upload"])
    part, parts = int(data.get("part") or 0), int(data.get("parts") or 1)
    if not re.fullmatch(r"[A-Za-z0-9-]{16,64}", upload):
        raise ValueError("upload must be a random id of 16 to 64 letters and digits")
    if not 1 <= parts <= MAX_PARTS or not 0 <= part < parts:
        raise ValueError(f"part must be below parts, and parts at most {MAX_PARTS}")
    s3, bucket, key = ctx.S3_CLIENT, ctx.S3_DATA, f"{PREFIX}{owner + '/' if owner else ''}{upload}/"
    if part == 0:
        sweep(ctx)
    if part < parts - 1:
        s3.put_object(Bucket=bucket, Key=f"{key}{part}", Body=chunk)
        return None, {"ok": True, "received": part + 1, "parts": parts}
    try:
        content = b"".join(s3.get_object(Bucket=bucket, Key=f"{key}{i}")["Body"].read() for i in range(parts - 1))
    except Exception:
        raise ValueError("a part of the file is missing: send the file again")
    for i in range(parts - 1):
        s3.delete_object(Bucket=bucket, Key=f"{key}{i}")
    return content + chunk, None
