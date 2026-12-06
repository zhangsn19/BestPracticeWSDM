"""Run an optional official test-mode trial of a revision learned in disjoint replays."""

import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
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
    replay_inputs: dict = field(default_factory=dict)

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
    originals = {}
    replayed = first | second
    for path in paths:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if (
                row.get("event") != "feedback_revision_input"
                or row.get("post_id") not in replayed
            ):
                continue
            text, score = row["original_draft"], row["original_score"]
            if (
                not isinstance(text, str)
                or not text
                or sha256(text.encode()).hexdigest() != row.get("original_digest")
                or type(score) not in (float, int)
                or not math.isfinite(score)
                or score > 0
            ):
                raise ValueError("Invalid archived revision input")
            originals[row["post_id"]] = text, score
    return Pilot(
        discovery["blinded_trait"], replayed, rejected_drafts(old_logs), originals
    )


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS revision_pilot (
        model TEXT, trait TEXT, post TEXT, arm TEXT, replayed INTEGER, draft TEXT, outcome TEXT,
        generated INTEGER DEFAULT 0, PRIMARY KEY(model,trait,post))""")

    db.execute("""CREATE TABLE IF NOT EXISTS revision_pilot_inputs(
        model TEXT,trait TEXT,post TEXT,draft TEXT,score REAL,PRIMARY KEY(model,trait,post))""")
    db.execute("""CREATE TABLE IF NOT EXISTS revision_pilot_released_inputs(
        model TEXT,trait TEXT,post TEXT,draft TEXT,score REAL,PRIMARY KEY(model,trait,post))""")


def freeze_inputs(db, pilot, model):
    # Capture candidates before this page's evaluations can evict them. Existing
    # assignments and submissions already have durable records of their own.
    with db:
        used = db.execute("SELECT count(*) FROM revision_pilot WHERE model=? AND trait=?",
                          (model, pilot.trait)).fetchone()[0]
        if used >= LIMIT:
            db.execute("""INSERT OR IGNORE INTO revision_pilot_released_inputs
                          SELECT model,trait,post,draft,score FROM revision_pilot_inputs WHERE model=? AND trait=?""",
                       (model,pilot.trait))
            db.execute("DELETE FROM revision_pilot_inputs WHERE model=? AND trait=?", (model, pilot.trait))
            return
        db.execute(
            """DELETE FROM revision_pilot_inputs WHERE model=? AND trait=?
                    AND EXISTS(SELECT 1 FROM submissions s WHERE s.mode='test'
                    AND s.post=revision_pilot_inputs.post)""",
            (model, pilot.trait),
        )
        reservations = db.execute(
            """SELECT
          (SELECT count(*) FROM revision_pilot WHERE model=? AND trait=?) +
          (SELECT count(*) FROM revision_pilot_inputs WHERE model=? AND trait=?)""",
            (model, pilot.trait, model, pilot.trait),
        ).fetchone()[0]
        if reservations >= LIMIT:
            return
        rows = db.execute(
            """SELECT post,draft,score FROM (
           SELECT post,draft,score,row_number() OVER(PARTITION BY post ORDER BY score DESC,digest) AS rank
           FROM learning_examples e WHERE model=? AND mode='test' AND positive=0
           AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='test' AND s.post=e.post)
           AND NOT EXISTS(SELECT 1 FROM revision_pilot p WHERE p.model=e.model AND p.trait=? AND p.post=e.post)
           AND NOT EXISTS(SELECT 1 FROM revision_pilot p WHERE p.model=e.model AND p.post=e.post
                          AND (p.outcome IS NULL OR p.outcome='error'))
           AND NOT EXISTS(SELECT 1 FROM research_trait_cases r WHERE r.model=e.model AND r.post=e.post
                          AND (r.outcome IS NULL OR r.outcome='error'))
           AND NOT EXISTS(SELECT 1 FROM revision_pilot_inputs p WHERE p.model=e.model AND p.trait=? AND p.post=e.post))
           WHERE rank=1 ORDER BY post LIMIT ?""",
            (model, pilot.trait, pilot.trait, LIMIT - reservations),
        ).fetchall()
        db.executemany(
            "INSERT OR IGNORE INTO revision_pilot_inputs VALUES(?,?,?,?,?)",
            ((model, pilot.trait, p, d, s) for p, d, s in rows),
        )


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
            original = pilot.replay_inputs.get(pid)
            if not original:
                frozen = db.execute(
                    "SELECT draft,score FROM revision_pilot_inputs WHERE model=? AND trait=? AND post=?",
                    (model, pilot.trait, pid),
                ).fetchone()
                current = (
                    frozen
                    or db.execute(
                        """SELECT draft,score FROM learning_examples WHERE model=? AND mode='test' AND post=?
                       AND positive=0 ORDER BY score DESC,digest LIMIT 1""",
                        (model, pid),
                    ).fetchone()
                )
                options = [r for r in (current, pilot.legacy.get(pid)) if r]
                if not options:
                    continue
                original = max(options, key=lambda r: r[1])
            draft, _ = original
            arm = (
                "guided"
                if sha256((pilot.trait + "/" + pid).encode()).digest()[0] < 128
                else "standard"
            )
            db.execute(
                "INSERT INTO revision_pilot(model,trait,post,arm,replayed,draft) VALUES(?,?,?,?,?,?)",
                (model, pilot.trait, pid, arm, int(pid in pilot.replayed), draft),
            )
            db.execute(
                "DELETE FROM revision_pilot_inputs WHERE model=? AND trait=? AND post=?",
                (model, pilot.trait, pid),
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
