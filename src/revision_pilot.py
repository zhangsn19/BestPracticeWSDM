"""Run an optional official test-mode trial of a revision learned in disjoint replays."""

import json
import time
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256

from quality import rate
from replay_feedback_revisions import discovery_result
from replay_rewrites import rejected_drafts

PHASE = "revision_pilot"
LIMIT = 48


@dataclass(frozen=True)
class Pilot:
    trait: str
    replayed: set
    legacy: dict

    @property
    def key(self):
        return "test/" + PHASE + "/" + self.trait


def from_replays(paths, model, old_logs):
    discovery, first = discovery_result(paths[0], model)
    second = set()
    confirmation = None
    for line in paths[1].read_text().splitlines():
        row = json.loads(line)
        if row.get("event") == "feedback_revision_pair":
            second.add(row["post_id"])
        elif (
            row.get("event") == "design_replay_result"
            and row.get("dimension") == "feedback_revision"
        ):
            confirmation = row
    if (
        not confirmation
        or confirmation.get("stage") != "confirmation"
        or confirmation.get("model") != model
        or len(second) != confirmation["selected"]
        or not second
        or first & second
        or confirmation["candidate_policy"] != discovery["candidate_policy"]
        or confirmation["blinded_trait"] != discovery["blinded_trait"]
    ):
        raise ValueError(
            "Expected disjoint discovery and confirmation runs for the same instruction"
        )
    return Pilot(discovery["blinded_trait"], first | second, rejected_drafts(old_logs))


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS revision_pilot (
        model TEXT, trait TEXT, post TEXT, arm TEXT, replayed INTEGER, draft TEXT, outcome TEXT,
        generated INTEGER DEFAULT 0, PRIMARY KEY(model,trait,post))""")


def targets(db, pilot, model, gen, posts):
    available = (
        LIMIT
        - db.execute(
            "SELECT count(*) FROM revision_pilot WHERE model=? AND trait=?",
            (model, pilot.trait),
        ).fetchone()[0]
    )
    found = {}
    with db:
        for post in posts:
            pid = post.post.post_id
            skip = db.execute(
                """SELECT 1 WHERE
                NOT EXISTS(SELECT 1 FROM work WHERE mode=? AND post=? AND retry_at IS NULL)
                OR EXISTS(SELECT 1 FROM submissions WHERE mode='test' AND post=?)
                OR EXISTS(SELECT 1 FROM pairs WHERE generation=? AND post=?)
                OR EXISTS(SELECT 1 FROM quality_assignments WHERE mode='test' AND generation=? AND post=?)
                OR EXISTS(SELECT 1 FROM work WHERE mode=? AND post=? AND (retry_at IS NULL OR retry_at>?))""",
                (
                    "test/" + model,
                    pid,
                    pid,
                    gen,
                    pid,
                    gen,
                    pid,
                    pilot.key,
                    pid,
                    time.time(),
                ),
            ).fetchone()
            if skip:
                continue
            saved = db.execute(
                "SELECT draft FROM revision_pilot WHERE model=? AND trait=? AND post=?",
                (model, pilot.trait, pid),
            ).fetchone()
            if saved:
                if saved[0] is not None:
                    found[pid] = post
                continue
            if available <= 0:
                continue
            current = db.execute(
                """SELECT draft,score FROM learning_examples WHERE model=? AND mode='test'
                                  AND post=? AND positive=0 ORDER BY score DESC,digest LIMIT 1""",
                (model, pid),
            ).fetchone()
            options = [r for r in (current, pilot.legacy.get(pid)) if r]
            if not options:
                continue
            draft, _ = max(options, key=lambda r: r[1])
            arm = (
                "guided"
                if sha256((pilot.trait + "/" + pid).encode()).digest()[0] < 128
                else "standard"
            )
            db.execute(
                "INSERT INTO revision_pilot(model,trait,post,arm,replayed,draft) VALUES(?,?,?,?,?,?)",
                (model, pilot.trait, pid, arm, int(pid in pilot.replayed), draft),
            )
            available -= 1
            found[pid] = post
    return found


def finish(db, model, trait, post, decision):
    db.execute(
        """UPDATE revision_pilot SET outcome=?, generated=max(generated,?),
               draft=CASE WHEN ?='error' THEN draft END WHERE model=? AND trait=? AND post=?""",
        (
            decision.outcome,
            int(decision.generated or decision.note is not None),
            decision.outcome,
            model,
            trait,
            post,
        ),
    )


def results(db):
    groups = defaultdict(list)
    for (
        model,
        trait,
        arm,
        replayed,
        outcome,
        generated,
        submitted,
        value,
    ) in db.execute("""
        SELECT p.model,p.trait,p.arm,p.replayed,p.outcome,p.generated,s.post,q.value FROM revision_pilot p
        LEFT JOIN submissions s ON s.post=p.post AND s.mode='test' AND s.stage='confirmed'
            AND s.arm=('revision_pilot/'||p.trait||'/'||p.arm) AND p.outcome='positive'
        LEFT JOIN official_quality q ON q.post=s.post AND q.mode=s.mode"""):
        groups[model, trait, arm, replayed].append(
            (outcome, generated, submitted, value)
        )
    return [
        {
            "model": model,
            "trait": trait,
            "arm": arm,
            "in_prior_replay": bool(replayed),
            "assigned": len(rows),
            "attempted": sum(r[0] is not None for r in rows),
            "drafted": sum(r[1] for r in rows),
            "errors": sum(r[0] == "error" for r in rows),
            "x_positive": sum(r[0] == "positive" for r in rows),
            "official_three_high": rate([r[3] for r in rows if r[2] is not None]),
        }
        for (model, trait, arm, replayed), rows in sorted(groups.items())
    ]
