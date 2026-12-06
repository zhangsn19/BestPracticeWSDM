"""Freeze a qualification trial based on the first two observed research decisions."""

import argparse
import json
import os
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import rsi
import rsi_feedback
from retry_yield import read_events

TRIAL_GROUPS = {"prior_verified", "prior_evidence_failure", "twice_insufficient"}


def signal(first_two):
    outcomes = [r["outcome"] for r in first_two]
    if "NO NOTE NEEDED" in outcomes:
        return (
            "twice_no_note_needed"
            if outcomes.count("NO NOTE NEEDED") == 2
            else "one_no_note_needed"
        )
    if any(r.get("verified") for r in first_two):
        return "prior_verified"
    if "DRAFT FAILED EVIDENCE CHECK" in outcomes:
        return "prior_evidence_failure"
    if outcomes == ["NOT ENOUGH EVIDENCE"] * 2:
        return "twice_insufficient"
    return "other"


def history(db, model, log):
    receipts = {
        p: (at, text, grade)
        for p, at, text, grade in db.execute(
            """SELECT s.post,s.at,CASE WHEN s.draft_digest IS NULL OR s.draft_digest=s.receipt_digest
               THEN s.receipt_digest END,q.value FROM submissions s LEFT JOIN official_quality q USING(mode,post)
           WHERE s.mode='test' AND s.stage='confirmed' AND s.note_id IS NOT NULL"""
        )
    }
    by_post = defaultdict(list)
    batch_model = None
    for row in read_events(log):
        if row.get("event") in {"started", "batch"}:
            batch_model = row.get("model", batch_model)
        if (
            row.get("event") == "draft_attempt"
            and row.get("mode") == "test"
            and (row.get("research_model") or batch_model) == model
            and row.get("stage") in {"initial", "rewrite"}
            and row.get("outcome") not in {"error", "PREVIOUSLY SCORED DRAFT"}
        ):
            at = datetime.fromisoformat(row["at"])
            if at.tzinfo:
                by_post[row["post_id"]].append((at.timestamp(), row))
    stats, signals = defaultdict(Counter), {}
    for post, rows in by_post.items():
        rows.sort(key=lambda item: item[0])
        initial = [(at, r) for at, r in rows if r["stage"] == "initial"]
        if len(initial) < 2:
            continue
        cutoff = initial[1][0]
        submitted, receipt, grade = receipts.get(post, (float("inf"), None, None))
        if submitted <= cutoff or any(
            at <= cutoff and r["outcome"] == "positive" for at, r in rows
        ):
            continue
        kind = signal([r for _, r in initial[:2]])
        # A receipt may arrive between two retries. Only drafts available before it count.
        later = [r for at, r in rows if cutoff < at <= submitted]
        matched = next(
            (
                r
                for r in reversed(later)
                if receipt
                and r.get("draft_hash") == receipt
                and r["outcome"] == "positive"
                and r.get("verified")
            ),
            None,
        )
        counts = stats[kind]
        counts.update(
            posts=1,
            later_initial=int(any(r["stage"] == "initial" for r in later)),
            later_rewrite=int(any(r["stage"] == "rewrite" for r in later)),
        )
        if matched and grade == 1:
            counts["three_high_on_" + matched["stage"]] += 1
        if post not in receipts and not any(
            r["outcome"] == "positive" for _, r in rows
        ):
            signals[post] = kind
    return stats, signals


def eligible_posts(db, trial):
    return {
        r[0]
        for r in db.execute(
            """SELECT post FROM work WHERE mode='test/'||:model AND retry_at IS NULL
           EXCEPT SELECT post FROM submissions WHERE mode='test'
           EXCEPT SELECT post FROM quality_assignments WHERE mode='test' AND generation=:gen
           EXCEPT SELECT post FROM research_trait_cases WHERE model=:model
           EXCEPT SELECT post FROM revision_pilot_inputs WHERE model=:model
           EXCEPT SELECT post FROM revision_pilot WHERE model=:model AND (outcome IS NULL OR outcome='error')
           EXCEPT SELECT post FROM author_context_trials WHERE model=:model AND (served_outcome IS NULL OR served_outcome='error')
           EXCEPT SELECT post FROM score_retry_cases WHERE model=:model AND (outcome IS NULL OR outcome='error')
           EXCEPT SELECT post FROM evidence_retries WHERE draft IS NOT NULL""",
            {"model": trial.model, "gen": trial.generation},
        )
    }


def freeze(db, model, log, path, per_group, seed):
    from research_plan import save_plan

    trial = rsi.latest_trial(db, model)
    if not trial:
        raise ValueError("Missing qualification trial")
    if path.exists():
        raise FileExistsError(path)
    stats, signals = history(db, model, log)
    pool = defaultdict(list)
    for post in eligible_posts(db, trial):
        if signals.get(post) in TRIAL_GROUPS:
            pool[signals[post]].append(post)
    chosen = {}
    for kind, posts in pool.items():
        size = min(per_group, len(posts))
        ordered = sorted(
            posts, key=lambda p: sha256(f"{seed}/draw/{p}".encode()).digest()
        )
        chosen.update((p, kind) for p in ordered[: size - size % 2])
    if not chosen:
        raise ValueError("No group contains two eligible posts")
    base = rsi.ResearchStrategy.decode(trial.serving_policy)
    tried = {
        rsi.ResearchStrategy.decode(row[0])
        for row in db.execute(
            "SELECT challenger FROM experiments WHERE mode='test' AND model=?", (model,)
        )
    }
    for pair in db.execute(
        "SELECT control,candidate FROM qualification_plan_setup WHERE model=?", (model,)
    ):
        tried.update(rsi.ResearchStrategy.decode(policy) for policy in pair)
    feedback_row = db.execute(
        "SELECT value FROM state WHERE key='feedback_test'"
    ).fetchone()
    feedback = json.loads(feedback_row[0]) if feedback_row else {}
    feedback.update(rsi_feedback.operational(log.parent, "test"))
    feedback["observed_research_retries"] = stats
    feedback["prospective_population"] = (
        "Previously unsubmitted posts in three first-two-attempt strata. Both arms research the original post afresh, independently verify and receive the same X precheck. Neither arm sees the old drafts or stratum."
    )
    past = [
        dict(row)
        for row in db.execute(
            """SELECT d.dimension,d.hypothesis,e.phase FROM learning_designs d
             JOIN experiments e USING(generation) WHERE model=? AND mode='test' ORDER BY generation DESC LIMIT 12""",
            (model,),
        )
    ]
    candidate, dimension, hypothesis = rsi_feedback.design(
        base,
        tried,
        rsi.experiment_history(db, model, "test"),
        feedback,
        rsi_feedback.diagnosed_groups(db, model, "test"),
        past,
    )
    plan = {
        "version": 3,
        "name": "early_research_signals_v1",
        "model": model,
        "generation": trial.generation,
        "base_policy": trial.serving_policy,
        "candidate": candidate,
        "dimension": dimension,
        "hypothesis": hypothesis,
        "seed": seed,
        "posts": chosen,
        "eligible": sum(map(len, pool.values())),
        "eligible_by_signal": {k: len(ids) for k, ids in pool.items()},
        "retrospective": stats,
    }
    save_plan(path, plan)
    return {
        k: v for k, v in plan.items() if k not in {"posts", "candidate", "base_policy"}
    } | {"chosen": dict(Counter(chosen.values()))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    parser.add_argument("--log", type=Path, default=Path(".run/competition.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--per-group",
        type=int,
        default=12,
        choices=range(2, 101, 2),
        metavar="EVEN_2..100",
    )
    parser.add_argument("--seed", default="early-research-signals-v1")
    args = parser.parse_args()
    os.environ["NOTE_MODEL_NAME"] = args.model
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        print(
            json.dumps(
                freeze(
                    db, args.model, args.log, args.output, args.per_group, args.seed
                ),
                indent=2,
            )
        )
