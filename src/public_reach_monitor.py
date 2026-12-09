"""Measure original-post impressions at fixed ages of confirmed Community Notes."""

import sqlite3
import time
from collections import Counter
from contextlib import closing, contextmanager
from threading import Event, Thread

from iterate import record
from public_fresh_reach import READING_WINDOW
from public_reach_pace import current_counts
from quality import snowflake_timestamp


def sample(db, status_of):
    """Read up to one X page. A request spanning the edge of a window cannot fill it."""
    now = time.time()
    since = db.execute(
        "SELECT value FROM state WHERE key='published_reach_since'"
    ).fetchone()
    if since is None:
        return
    limited = db.execute(
        "SELECT value FROM state WHERE key='published_reach_lookup_after'"
    ).fetchone()
    if limited and now < float(limited[0]):
        return

    due = []
    for post, nid, hours in db.execute(
        """
        SELECT s.post,s.note_id,w.hours FROM submissions s CROSS JOIN (SELECT 0 hours UNION ALL SELECT 4) w
        WHERE s.mode='public' AND s.stage='confirmed'
          AND NOT EXISTS (SELECT 1 FROM published_post_impressions r WHERE r.note_id=s.note_id AND r.hours=w.hours)
          AND NOT EXISTS (SELECT 1 FROM published_reach_lookups l WHERE l.note_id=s.note_id AND l.hours=w.hours
                          AND l.completed>?)
    """,
        (now - 60,),
    ):
        if not str(nid).isascii() or not str(nid).isdecimal():
            continue
        published = snowflake_timestamp(nid)
        start = published + hours * 3600
        if published >= float(since[0]) and start <= now < start + READING_WINDOW:
            due.append((start, post, nid, hours))
    if not due:
        return
    due = sorted(due)[:100]
    requested = time.time()
    try:
        values = current_counts([post for _, post, _, _ in due])
    except Exception as exc:  # noqa: BLE001 -- the optional read must not stop future windows
        status = status_of(exc)
        failure = "rate_limited" if status == 429 else "lookup_error"
        values = {}
    else:
        failure = "no_matching_count"
    completed = time.time()
    outcomes = Counter()
    with db:
        if failure == "rate_limited":
            db.execute(
                "INSERT OR REPLACE INTO state VALUES('published_reach_lookup_after',?)",
                (str(completed + 900),),
            )
        for start, post, nid, hours in due:
            value = values.get(post)
            if value is None:
                outcome = failure
            elif (
                not start
                <= requested
                <= value["at"]
                <= completed
                < start + READING_WINDOW
            ):
                outcome = "outside_window"
            else:
                inserted = db.execute(
                    """INSERT OR IGNORE INTO published_post_impressions
                    (note_id,hours,requested,observed,impressions,source) VALUES(?,?,?,?,?,'post_lookup')""",
                    (nid, hours, requested, value["at"], value["count"]),
                ).rowcount
                outcome = "saved" if inserted else "already_recorded"
            db.execute(
                "INSERT INTO published_reach_lookups VALUES(?,?,?,?,?)",
                (nid, hours, requested, completed, outcome),
            )
            outcomes[outcome] += 1
    return dict(outcomes)


@contextmanager
def monitor(path, log, status_of):
    """Use a separate DB connection so long research batches do not delay the readings."""
    stop = Event()

    def run():
        with closing(sqlite3.connect(path, timeout=5)) as db:
            record(log, event="published_reach_monitor_started")
            while not stop.is_set():
                try:
                    outcomes = sample(db, status_of)
                    if outcomes:
                        record(log, event="published_reach_lookup", outcomes=outcomes)
                except sqlite3.Error as exc:
                    record(
                        log,
                        event="published_reach_storage_error",
                        error=type(exc).__name__,
                    )
                stop.wait(10)

    thread = Thread(target=run, name="published-reach-monitor", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
