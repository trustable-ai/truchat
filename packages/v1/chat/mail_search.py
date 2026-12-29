"""Retrieve excerpts of the emails imported by v1/mail, only for the signed-in user's own mailbox.

v1/mail keeps one mailbox session per truchat user in Redis, under mail-session:<owner>; its "account" id
tags that user's imported emails in Milvus. No signed-in user, no mailbox session: no emails.
"""
import json

import session

COLLECTION = "truchat_mail"
TOP_K = 4


def account_for(ctx, owner):
    """Return the account id of the user's open v1/mail session, or None."""
    store = getattr(ctx, "REDIS", None)
    if store is None or not owner:
        return None
    try:
        raw = store.get(session.redis_key(ctx, f"mail-session:{owner}"))
        return json.loads(raw).get("account") if raw else None
    except Exception as e:
        print("mail session lookup failed:", e)
        return None


def search(milvus, account, query, limit=TOP_K):
    """Same result shape as docs_search.search."""
    if milvus is None or not account or not query.strip():
        return []
    try:
        if not milvus.has_collection(COLLECTION):
            return []
        milvus.load_collection(COLLECTION)
        hits = milvus.search(COLLECTION, data=[query], anns_field="sparse", limit=limit,
                             filter=f'account == "{account}"',
                             output_fields=["mailbox", "uid", "part", "subject", "sender", "date", "text"],
                             search_params={"metric_type": "BM25"})
    except Exception as e:
        print("email search failed:", e)
        return []
    results = []
    for h in hits[0]:
        e = h["entity"]
        what = f"Attachment {e['part']} of email" if e["part"] else "Email"
        if h["distance"]:
            results.append({"key": f"{e['mailbox']}/{e['uid']}", "text": e["text"], "score": h["distance"],
                            "title": f"{what} \"{e['subject']}\" from {e['sender']}, {e['date'][:10]}"})
    return results
