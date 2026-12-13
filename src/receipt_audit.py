"""Read-only X review of the published text. Never queue, edit or send a Note."""

import json
import time
from contextlib import suppress
from hashlib import sha256
from pathlib import Path

import public_source_review
from check_scores import get_notes_written
from cnapi.xurl_util import check_xurl_ready
from data_models import ProposedMisleadingNote
from iterate import record
from note_writer.llm_util import model_api_key


def _log(log, result):
    with suppress(Exception):
        record(Path(log), event="public_receipt_audit", **result)


def _review(db, log, row, receipt, hosts):
    nid, post, draft = row
    info = (receipt or {}).get("info") or {}
    text = info.get("text")
    digest = sha256(text.encode()).hexdigest() if isinstance(text, str) and text.strip() else ""
    result = dict(note_id=nid, post_id=post, digest=digest, verdict="retry",
                  reason="receipt_pending", audit={},
                  draft_matches=digest == draft if digest and draft else None)
    if str(info.get("post_id") or (receipt or {}).get("post_id")) == post and digest:
        cached = db.execute("""SELECT result FROM receipt_audits
            WHERE note_id=? AND post_id=? AND digest=? AND verdict IN ('approved','withhold')""",
            (nid, post, digest)).fetchone()
        if cached:
            return json.loads(cached[0])
        try:
            note = ProposedMisleadingNote(post_id=post, note_text=text,
                                          misleading_tags=info["misleading_tags"],
                                          trustworthy_sources=info["trustworthy_sources"])
            if not model_api_key() or check_xurl_ready():
                result["reason"] = "credentials_unavailable"
            else:
                audit = result["audit"]
                result["verdict"] = public_source_review.review_for_public_send(
                    note, hosts, audit, expected_post=post)
                result["reason"] = audit.get("reason")
        except Exception as exc:
            result.update(verdict="retry", reason=type(exc).__name__)
    elif digest:
        # Do not attribute another post's evidence to this submission.
        result.update(reason="receipt_post_mismatch", digest="", draft_matches=None)
    # A savepoint does not commit a surrounding writer transaction. No network I/O inside it.
    db.execute("SAVEPOINT receipt_audit")
    try:
        db.execute("DELETE FROM receipt_audits WHERE note_id=? AND digest=''", (nid,))
        db.execute("""INSERT OR REPLACE INTO receipt_audits
            (note_id,post_id,digest,verdict,reason,checked,result) VALUES(?,?,?,?,?,?,?)""",
            (nid, post, result["digest"], result["verdict"], result["reason"], time.time(),
             json.dumps(result, ensure_ascii=False)))
    except Exception:
        db.execute("ROLLBACK TO receipt_audit")
        raise
    finally:
        db.execute("RELEASE receipt_audit")
    _log(log, result)
    return result


def run(db, log, *, notes=None, hosts=(), note_id=None):
    """Return audit results for locally confirmed public sends, reusing identical receipts."""
    results = []
    try:
        db.execute("""CREATE TABLE IF NOT EXISTS receipt_audits(
            note_id TEXT,post_id TEXT,digest TEXT,verdict TEXT,reason TEXT,checked REAL,result TEXT,
            PRIMARY KEY(note_id,post_id,digest))""")
        nid = str(note_id) if note_id is not None else None
        rows = db.execute("""SELECT note_id,post,draft_digest FROM submissions
            WHERE mode='public' AND stage='confirmed' AND send_attempted=1 AND note_id IS NOT NULL
              AND (? IS NULL OR note_id=?)""", (nid, nid)).fetchall()
        if not rows:
            return []
        if notes is None:
            if not model_api_key() or check_xurl_ready():
                return []
            notes = get_notes_written(test_mode=False)
        receipts = {str(n["id"]): n for n in notes if isinstance(n, dict) and n.get("id")}
        for row in rows:
            try:
                results.append(_review(db, log, row, receipts.get(row[0]), hosts))
            except Exception as exc:
                _log(log, dict(note_id=row[0], post_id=row[1], verdict="retry", reason=type(exc).__name__))
    except Exception as exc:
        _log(log, dict(note_id=note_id, verdict="retry", reason=type(exc).__name__))
    return results
