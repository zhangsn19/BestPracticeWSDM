"""Track original-post attachments, model inputs and formal receipt outcomes in each period."""

import json
from collections import Counter
from datetime import datetime

from note_writer.write_note import attached_images
from quality import PUBLIC_AGE, rate, rating_label


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS public_media_posts(
        post TEXT PRIMARY KEY, has_original INTEGER, usable_images INTEGER NOT NULL, recorded REAL NOT NULL)""")


def capture(db, posts, now):
    # Previously seen baseline posts never enter public_feed_impressions. A later page may
    # supply the first measurement for a genuine arrival observed before this feature existed.
    visible = {context.post.post_id: context for context in posts}
    if not visible:
        return
    placeholders = ",".join("?" for _ in visible)
    missing = db.execute(
        f"""SELECT i.post FROM public_feed_impressions i LEFT JOIN public_media_posts m USING(post)
            WHERE m.post IS NULL AND i.post IN ({placeholders})""",
        tuple(visible),
    ).fetchall()
    rows = []
    for (pid,) in missing:
        context = visible[pid]
        post = context.post
        present = True if post.media else post.attachment_count
        rows.append(
            (
                pid,
                None if present is None else bool(present),
                len(attached_images(context)),
                now,
            )
        )
    if rows:
        with db:
            db.executemany(
                "INSERT OR IGNORE INTO public_media_posts VALUES(?,?,?,?)", rows
            )


def draft_inputs(log):
    if not log.is_file():
        return
    with log.open("rb") as stream:
        for line in stream:
            if b'"draft_attempt"' not in line or b'"public"' not in line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if (
                isinstance(row, dict)
                and row.get("event") == "draft_attempt"
                and row.get("mode") == "public"
            ):
                yield row


def summarize(db, log, start, end, now):
    # Public draft traces already record the actual research input, including shadow and retry
    # passes. An uninstrumented call has no recorded input count.
    supplied = {}
    for row in draft_inputs(log):
        count = row.get("attached_images")
        if type(count) is not int or count < 0 or not row.get("post_id"):
            continue
        try:
            stamp = datetime.fromisoformat(row["at"])
            if stamp.tzinfo is None:
                continue
            at = stamp.timestamp()
        except (ValueError, KeyError, TypeError):
            continue
        if at < 0 or at >= end or at > now:
            continue
        key = (start if at >= start else 0, row["post_id"])
        supplied[key] = max(supplied.get(key, 0), count)
    groups = {1: "with_original_media", 0: "without_original_media", None: "unknown"}
    media = {
        p: (groups[flag], images)
        for p, flag, images in db.execute(
            "SELECT post,has_original,usable_images FROM public_media_posts"
        )
    }
    report = {}
    for window, stop, name in (
        (0, start, "before_scoring"),
        (start, end, "scoring_window"),
    ):
        buckets = {
            k: Counter(
                arrivals=0,
                attempted=0,
                drafted=0,
                attempted_with_usable_image=0,
                attempted_supplied_image=0,
                attempted_without_image=0,
                attempted_input_unrecorded=0,
                confirmed_submissions=0,
                currently_crh=0,
                awaiting_72h=0,
                current_status_unknown=0,
            )
            for k in groups.values()
        }
        grades = {k: [] for k in buckets}
        for (p,) in db.execute(
            "SELECT post FROM public_feed_impressions WHERE seen_at>=? AND seen_at<? AND seen_at<=?",
            (window, stop, now),
        ):
            group, _ = media.get(p, ("unknown", 0))
            buckets[group]["arrivals"] += 1
        for p, drafted in db.execute(
            "SELECT post,drafted FROM public_attempts WHERE window_start=?", (window,)
        ):
            group, images = media.get(p, ("unknown", 0))
            used = supplied.get((window, p))
            buckets[group].update(
                attempted=1,
                drafted=drafted,
                attempted_with_usable_image=int(images > 0),
                attempted_supplied_image=int(used is not None and used > 0),
                attempted_without_image=int(used == 0),
                attempted_input_unrecorded=int(used is None),
            )
        for p, at, rating, grade in db.execute(
            """SELECT s.post,s.at,s.rating,q.value FROM submissions s
                         LEFT JOIN official_quality q ON s.mode=q.mode AND s.post=q.post
                         WHERE s.mode='public' AND s.stage='confirmed' AND s.note_id IS NOT NULL
                           AND s.at>=? AND s.at<? AND s.at<=?""",
            (window, stop, now),
        ):
            group, _ = media.get(p, ("unknown", 0))
            label = rating_label(rating)
            buckets[group].update(
                confirmed_submissions=1,
                currently_crh=int(label == "CRH"),
                current_status_unknown=int(label is None),
                awaiting_72h=int(now - at < PUBLIC_AGE),
            )
            if now - at >= PUBLIC_AGE:
                grades[group].append(grade)
        report[name] = {
            group: {
                **counts,
                "current_crh_fraction_of_confirmed": counts["currently_crh"]
                / counts["confirmed_submissions"]
                if counts["confirmed_submissions"]
                else None,
                "crh_at_72h_among_mature": rate(grades[group]),
            }
            for group, counts in buckets.items()
        }
    return report
