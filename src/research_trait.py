"""Freeze disjoint qualification research assignments before collecting official outcomes."""

import json
import time
from collections import Counter
from dataclasses import replace
from hashlib import sha256

import rsi
from quality import rate
from replay_feedback_revisions import TRAITS
from retry_yield import read_events, scored_versions

PHASE = "research_trait"
SIZE = 24


def initialize(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS research_trait_setup(
            model TEXT PRIMARY KEY, trait TEXT, generation INTEGER, control TEXT,
            candidate TEXT, excluded INTEGER, eligible INTEGER);
        CREATE TABLE IF NOT EXISTS research_trait_cases(
            model TEXT,post TEXT,arm TEXT,prior_hashes TEXT,outcome TEXT,drafted INTEGER DEFAULT 0,
            PRIMARY KEY(model,post));
        CREATE TABLE IF NOT EXISTS qualification_plan_setup(
            model TEXT,name TEXT,generation INTEGER,control TEXT,candidate TEXT,eligible INTEGER,excluded INTEGER,
            PRIMARY KEY(model,name));
        CREATE TABLE IF NOT EXISTS qualification_plan_inputs(
            model TEXT,post TEXT,name TEXT,links TEXT,cited INTEGER DEFAULT 0,PRIMARY KEY(model,post));
    """)
    if "reader_leads_available" not in {c[1] for c in db.execute("PRAGMA table_info(qualification_plan_inputs)")}:
        with db:
            db.execute("ALTER TABLE qualification_plan_inputs ADD COLUMN reader_leads_available INTEGER")
    if "verified_host_count" not in {c[1] for c in db.execute("PRAGMA table_info(qualification_plan_inputs)")}:
        with db:
            db.execute("ALTER TABLE qualification_plan_inputs ADD COLUMN verified_host_count INTEGER")


def completed(path, model):
    rows = list(read_events(path))
    tested = {r["post_id"] for r in rows if r.get("event") == "detail_research_pair"}
    result = rows[-1] if rows else {}
    actual = {
        r["research_model"]
        for r in rows
        if r.get("event") == "draft_attempt" and r.get("research_model")
    }
    trait = next(
        (k for k, hint in TRAITS.items() if hint == result.get("candidate_policy")),
        None,
    )
    if (
        result.get("event") != "design_replay_result"
        or not trait
        or actual != {model}
        or result.get("model", model) != model
        or not tested
        or len(tested) != result.get("selected")
    ):
        raise ValueError("Expected a completed same-model paired research replay")
    return trait, tested, result["parent_generation"]


def freeze(db, model, paths, log):
    if db.execute(
        "SELECT 1 FROM research_trait_setup WHERE model=?", (model,)
    ).fetchone():
        return
    first, second = (completed(path, model) for path in paths)
    trait, previous, gen = first
    if trait != second[0] or gen != second[2] or previous & second[1]:
        raise ValueError(
            "Research trial requires disjoint replays of the same instruction and generation"
        )
    excluded = previous | second[1]
    trial = rsi.latest_trial(db, model)
    if not trial or trial.generation != gen:
        raise ValueError(
            "Research trial replays must match the current qualification generation"
        )
    base = rsi.ResearchStrategy.decode(trial.serving_policy)
    candidate = replace(
        base, instruction=(base.instruction + "\n" + TRAITS[trait]).strip()
    ).encode()
    history = scored_versions(read_events(log))
    eligible = {
        r[0]
        for r in db.execute(
            """
        SELECT post FROM work WHERE mode=:work AND retry_at IS NULL
        EXCEPT SELECT post FROM submissions WHERE mode='test'
        EXCEPT SELECT post FROM qualification_plan_inputs WHERE model=:model
        EXCEPT SELECT post FROM pairs WHERE generation=:gen
        EXCEPT SELECT post FROM quality_assignments WHERE mode='test' AND generation=:gen
        EXCEPT SELECT post FROM revision_pilot_inputs WHERE model=:model AND NOT EXISTS
            (SELECT 1 FROM revision_pilot p WHERE p.model=:model AND p.trait=revision_pilot_inputs.trait
             AND p.post=revision_pilot_inputs.post AND p.outcome IS NOT NULL AND p.outcome<>'error')
        EXCEPT SELECT post FROM score_retry_cases WHERE model=:model AND (outcome IS NULL OR outcome='error')
        EXCEPT SELECT post FROM author_context_trials WHERE model=:model AND (served_outcome IS NULL OR served_outcome='error')
    """,
            {"work": "test/" + model, "gen": gen, "model": model},
        )
    }
    pool = [
        p
        for p in (eligible & history.keys()) - excluded
        if all(s <= 0 for _, s, _ in history[p])
    ]

    def order(salt, post):
        return sha256(f"{PHASE}/{trait}/{salt}/{post}".encode()).digest()

    chosen = sorted(pool, key=lambda p: order("draw", p))[:SIZE]
    assigned = sorted(chosen, key=lambda p: order("arm", p))
    with db:
        db.execute(
            "INSERT INTO research_trait_setup VALUES(?,?,?,?,?,?,?)",
            (
                model,
                trait,
                gen,
                trial.serving_policy,
                candidate,
                len(excluded),
                len(pool),
            ),
        )
        db.executemany(
            "INSERT INTO research_trait_cases(model,post,arm,prior_hashes) VALUES(?,?,?,?)",
            [
                (
                    model,
                    p,
                    ("control", "detail")[i % 2],
                    json.dumps([h for _, _, h in history[p]]),
                )
                for i, p in enumerate(assigned)
            ],
        )


def pending(db, model, plan=""):
    return {
        p: (arm, json.loads(hashes), due)
        for p, arm, hashes, due in db.execute(
            """
        SELECT c.post,c.arm,c.prior_hashes,w.retry_at FROM research_trait_cases c
        LEFT JOIN work w ON w.post=c.post AND w.mode=?
        LEFT JOIN qualification_plan_inputs i ON i.model=c.model AND i.post=c.post
        WHERE c.model=? AND coalesce(i.name,'')=? AND (c.outcome IS NULL OR c.outcome='error')
        AND NOT EXISTS(SELECT 1 FROM submissions s WHERE s.mode='test' AND s.post=c.post)
    """,
            ("test/" + model + "/" + PHASE, model, plan),
        )
    }


def select(db, model, posts, reservations, limit, plan=""):
    now = time.time()
    targets = {}
    for post in posts:
        pid = post.post.post_id
        if pid in reservations and (reservations[pid][2] or 0) <= now:
            targets[pid] = post
            if len(targets) == limit:
                break
    if not targets:
        return None
    if plan:
        gen, control, candidate = db.execute(
            "SELECT generation,control,candidate FROM qualification_plan_setup WHERE model=? AND name=?",
            (model, plan),
        ).fetchone()
    else:
        gen, control, candidate = db.execute(
            "SELECT generation,control,candidate FROM research_trait_setup WHERE model=?",
            (model,),
        ).fetchone()
    return (
        targets,
        "test/" + model + "/" + PHASE,
        rsi.Trial(gen, model, control, candidate, PHASE),
    )


def results(db, model, plan=""):
    if plan:
        setup = db.execute(
            "SELECT name,eligible,excluded FROM qualification_plan_setup WHERE model=? AND name=?",
            (model, plan),
        ).fetchone()
    else:
        setup = db.execute(
            "SELECT trait,eligible,excluded FROM research_trait_setup WHERE model=?",
            (model,),
        ).fetchone()
    if not setup:
        return {}
    groups = {}
    for arm, outcome, drafted, confirmed, grade, cited, reader_leads, host_count in db.execute(
        """
        SELECT c.arm,c.outcome,c.drafted,s.note_id,
               CASE WHEN s.receipt_digest=s.draft_digest OR (s.receipt_digest IS NULL AND i.reader_leads_available IS NULL)
                    THEN q.value END, i.cited,i.reader_leads_available,i.verified_host_count
        FROM research_trait_cases c
        LEFT JOIN qualification_plan_inputs i ON i.model=c.model AND i.post=c.post
        LEFT JOIN submissions s ON s.mode='test' AND s.post=c.post AND s.stage='confirmed' AND s.arm=(?||'/'||c.arm)
        LEFT JOIN official_quality q ON q.post=s.post AND q.mode=s.mode WHERE c.model=? AND coalesce(i.name,'')=?
    """,
        (PHASE + ("/" + plan if plan else ""), model, plan),
    ):
        counts, grades = groups.setdefault(arm, (Counter(), []))
        counts.update(
            assigned=1,
            attempted=int(outcome is not None),
            drafted=drafted,
            errors=int(outcome == "error"),
            x_positive=int(outcome == "positive"),
            unchanged=int(outcome == "PREVIOUSLY SCORED DRAFT"),
        )
        if plan:
            counts["verified_drafts_citing_lead"] += int(bool(cited))
            counts["verified_with_observed_citations"] += int(host_count is not None)
            counts["verified_with_multiple_hosts"] += int(host_count is not None and host_count > 1)
        if reader_leads is not None:
            counts["attempted_with_reader_suggestions"] += reader_leads
            counts["attempted_without_reader_suggestions"] += 1 - reader_leads
            counts["three_high_with_reader_suggestions"] += int(reader_leads == 1 and grade == 1)
            counts["three_high_without_reader_suggestions"] += int(reader_leads == 0 and grade == 1)
        if confirmed:
            grades.append(grade)
    return {
        "trait": setup[0],
        "eligible_at_assignment": setup[1],
        "excluded_replay_posts": setup[2],
        "arms": {
            arm: {**counts, "official_three_high": rate(grades)}
            for arm, (counts, grades) in groups.items()
        },
    }
