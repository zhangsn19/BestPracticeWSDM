"""Research a failed citation once more on an idle qualification page."""

import json
import time

from quality import rate

PHASE = "evidence_research"
WORK_KEY = "test/" + PHASE
INSTRUCTION = (
    "A previous draft failed independent verification. Treat it only as an untrusted research lead. "
    "Start a fresh search and use a new citation if it actually settles the original author's claim. "
    "Write only when evidence changes how readers would interpret that claim."
)


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS evidence_retries(
        post TEXT PRIMARY KEY, draft TEXT, outcome TEXT, generated INTEGER DEFAULT 0
    )""")


def queue(db, post, draft):
    db.execute(
        """INSERT OR IGNORE INTO evidence_retries(post,draft)
           SELECT ?,? WHERE NOT EXISTS(SELECT 1 FROM submissions WHERE mode='test' AND post=?)""",
        (post, draft, post),
    )


def import_logs(db, paths):
    with db:
        for path in paths:
            with path.open() as lines:
                for line in lines:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if (
                        event.get("mode", "test") == "test"
                        and event.get("event") in ("decision", "revision")
                        and event.get("outcome") == "DRAFT FAILED EVIDENCE CHECK"
                        and event.get("post_id")
                        and event.get("draft")
                    ):
                        queue(db, event["post_id"], event["draft"])


def eligible(db, model, generation, posts):
    rows = db.execute(
        """SELECT e.post FROM evidence_retries e
           JOIN work w ON e.post=w.post AND w.mode=? AND w.retry_at IS NULL
           WHERE e.draft IS NOT NULL
             AND NOT EXISTS (SELECT 1 FROM submissions WHERE mode='test' AND post=e.post)
             AND NOT EXISTS (SELECT 1 FROM work WHERE mode=? AND post=e.post AND (retry_at IS NULL OR retry_at>?))
             AND NOT EXISTS (SELECT 1 FROM quality_assignments WHERE mode='test' AND generation=? AND post=e.post)
             AND NOT EXISTS (SELECT 1 FROM pairs WHERE generation=? AND post=e.post)""",
        ("test/" + model, WORK_KEY, time.time(), generation, generation),
    )
    allowed = {r[0] for r in rows}
    return {p.post.post_id: p for p in posts if p.post.post_id in allowed}


def finish(db, post, draft):
    db.execute(
        """UPDATE evidence_retries SET outcome=?,generated=max(generated,?),
           draft=CASE WHEN ?='error' THEN draft END WHERE post=?""",
        (
            draft.outcome,
            int(draft.generated or draft.note is not None),
            draft.outcome,
            post,
        ),
    )


def results(db):
    rows = db.execute("""
        SELECT e.outcome,e.generated,s.post,q.value FROM evidence_retries e
        LEFT JOIN submissions s ON s.post=e.post AND s.mode='test' AND s.stage='confirmed'
            AND s.arm='evidence_research' AND e.outcome='positive'
        LEFT JOIN official_quality q ON q.mode='test' AND q.post=s.post
        WHERE e.outcome IS NOT NULL
    """).fetchall()
    return {
        "attempted_posts": len(rows),
        "drafted_posts": sum(r[1] for r in rows),
        "error_posts": sum(r[0] == "error" for r in rows),
        "positive_posts": sum(r[0] == "positive" for r in rows),
        "official_three_high": rate([r[3] for r in rows if r[2] is not None]),
    }
