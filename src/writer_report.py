"""Read X quota or reconcile recent public receipts with locally approved Note text."""

import argparse
import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import dotenv

from check_scores import get_notes_written
from public_quota import quota
from quality import rating_label, receipt_status
from retry_yield import read_events


def compare(events, notes):
    """Match both IDs and the exact approved bytes. Do not infer a rating from an audit."""
    live = {str(n["id"]): n for n in notes}
    approvals, receipts, sent = {}, {}, {}
    for event in events:
        pid = str(event.get("post_id", ""))
        nid = str(event.get("note_id", ""))
        kind = event.get("event")
        if kind == "public_final_review" and event.get("verdict") == "approved":
            approvals[pid] = event
        elif kind == "submitted" and event.get("mode") == "public":
            sent[nid] = pid, approvals.get(pid, {})
        elif kind == "public_receipt_audit":
            receipts[nid, pid] = event
    result = []
    for nid, (pid, approval) in sent.items():
        note = live.get(nid, {})
        info = note.get("info") or {}
        text = info.get("text")
        digest = (
            sha256(text.encode()).hexdigest()
            if isinstance(text, str) and text.strip()
            else None
        )
        audit = receipts.get((nid, pid), {})
        post_ok = str(info.get("post_id") or note.get("post_id")) == pid
        body_ok = bool(digest and digest == approval.get("draft_hash"))
        result.append(
            {
                "note_id": nid,
                "post_id": pid,
                "matched": post_ok and body_ok,
                "post_match": post_ok,
                "body_match": body_ok,
                "original": approval.get("original"),
                "text": text if post_ok else None,
                "rating": rating_label(receipt_status(note)) if note else None,
                "audit": audit.get("verdict")
                if digest and digest == audit.get("digest")
                else None,
                "reason": audit.get("reason"),
            }
        )
    return result


def main():
    dotenv.load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log", type=Path, help="Also read public Note receipts for this local log"
    )
    parser.add_argument(
        "--since", type=datetime.fromisoformat, help="ISO timestamp with time zone"
    )
    args = parser.parse_args()
    if args.since and (not args.log or args.since.tzinfo is None):
        parser.error("--since requires --log and an explicit time zone")
    snapshot = quota()
    keys = (
        "can_write_notes",
        "daily_writing_limit",
        "notes_written_in_past_24_hours",
        "remaining_quota",
    )
    report = {
        "checked": datetime.now(UTC).isoformat(),
        "quota": {k: snapshot.get(k) for k in keys},
    }
    if args.log:
        events = read_events(args.log)
        if args.since:
            events = (
                e
                for e in events
                if e.get("at") and datetime.fromisoformat(e["at"]) >= args.since
            )
        report["submissions"] = compare(events, get_notes_written(test_mode=False))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
