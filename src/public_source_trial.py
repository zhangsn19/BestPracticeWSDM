"""Compare two evidence searches on a bounded share of open-quota research offers."""

from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256

from note_writer.write_note import READER_QUERY_RECIPE
from public_count_rate import count_and_rate
from quality import rating_label, snowflake_timestamp

LOCATOR_RECIPE = (
    "First identify the disputed event, subject and date. Use one query for the contemporaneous "
    "instrument, decision or original footage with those identifiers. Use the other for the passage, "
    "row or moment that distinguishes the claim from the strongest plausible alternative. For an "
    "investigation check which allegation the decision actually resolves."
)


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS public_quota_source_trials(
        post TEXT NOT NULL, policy_id TEXT NOT NULL, arm TEXT NOT NULL, at REAL NOT NULL,
        model TEXT NOT NULL, attempts INTEGER DEFAULT 0, drafted INTEGER DEFAULT 0,
        verified_digest TEXT, PRIMARY KEY(post,policy_id,model))""")


def assign(db, post, base, now, model):
    # Stable across restarts and retries. Half of originals retain the serving policy.
    bucket = sha256(("source-locator-v1/" + post).encode()).digest()[0] % 4
    if base.search_recipe or bucket >= 2:
        return base.encode(), None
    arm, recipe = (
        ("dated_record", READER_QUERY_RECIPE),
        ("disputed_passage", LOCATOR_RECIPE),
    )[bucket]
    policy = replace(base, search_recipe=recipe).encode()
    digest = sha256(policy.encode()).hexdigest()[:12]
    key = (post, digest, model)
    db.execute(
        """INSERT OR IGNORE INTO public_quota_source_trials(post,policy_id,model,arm,at)
        VALUES(?,?,?,?,?)""",
        (*key, arm, now),
    )
    return policy, key


def finish(db, key, drafted, digest):
    if key:
        db.execute(
            """UPDATE public_quota_source_trials SET attempts=attempts+1,
            drafted=max(drafted,?),verified_digest=COALESCE(?,verified_digest)
            WHERE post=? AND policy_id=? AND model=?""",
            (int(drafted), digest, *key),
        )


def feedback(db, votes, now):
    if not db.execute(
        "SELECT 1 FROM sqlite_master WHERE name='public_quota_source_trials'"
    ).fetchone():
        return []
    groups = defaultdict(Counter)
    rows = db.execute("""SELECT t.model,t.arm,t.at,t.attempts,t.drafted,t.verified_digest,
        s.note_id,r.rating,r.observed_age
        FROM public_quota_source_trials t LEFT JOIN submissions s ON s.mode='public' AND s.post=t.post
        AND s.stage='confirmed' AND s.arm='public_quota_research' AND s.policy_id=t.policy_id
        AND s.draft_digest=t.verified_digest AND s.receipt_digest=t.verified_digest
        LEFT JOIN public_rating_receipts r ON r.post=t.post AND r.note_id=s.note_id
        AND r.digest=t.verified_digest AND r.age_hours=72""")
    for model, arm, assigned_at, attempts, drafted, digest, nid, rating, age in rows:
        counts = groups[model, arm]
        counts["assigned"] += 1
        counts["completed_research"] += int(attempts > 0)
        counts["drafted"] += drafted
        counts["material_review_passed"] += int(digest is not None)
        # A quota original can remain eligible for at most 24h. Use a common 84h
        # receipt deadline after that even for assignments that never reached X.
        full_assignment_window = now >= assigned_at + (24 + 84) * 3600
        counts["mature_assignments"] += full_assignment_window
        if not nid:
            continue
        counts["exact_confirmed"] += 1
        count = votes.get(nid)
        if type(count) is int and count >= 0:
            counts["complete_day"] += 1
            counts["day_zero"] += count == 0
            counts["day_ten"] += count >= 10
            counts["day_votes"] += count
        else:
            counts["first_day_unavailable"] += 1
        sent = snowflake_timestamp(nid)
        label = rating_label(rating)
        observed = (
            label in {"CRH", "CRNH", "NMR"}
            and age is not None
            and 72 * 3600 <= age < 84 * 3600
        )
        if now >= sent + 84 * 3600:
            counts["mature_submissions"] += 1
            counts["mature_known"] += observed
            counts["mature_crh"] += observed and label == "CRH"
        if full_assignment_window:
            counts["mature_assigned_crh"] += observed and label == "CRH"
            counts["mature_assigned_unknown_submission"] += not observed
        if observed:
            counts["at_72h_" + label] += 1
        else:
            counts[
                "at_72h_pending" if now < sent + 84 * 3600 else "at_72h_missing"
            ] += 1
    return [
        dict(
            model=model,
            arm=arm,
            **counts,
            mature_crh_yield={
                "per_submitted_note": count_and_rate(
                    counts["mature_crh"], counts["mature_submissions"]
                ),
                "per_known_submission": count_and_rate(
                    counts["mature_crh"], counts["mature_known"]
                ),
                "per_research_assignment": count_and_rate(
                    counts["mature_assigned_crh"], counts["mature_assignments"]
                ),
                "unmatched_72h_labels_on_mature_submissions": counts[
                    "mature_submissions"
                ]
                - counts["mature_known"],
                "assignments_inside_followup": counts["assigned"]
                - counts["mature_assignments"],
            },
        )
        for (model, arm), counts in sorted(groups.items())
    ]
