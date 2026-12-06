"""Freeze source and search-query trials for the single qualification writer."""

import argparse
import json
import os
import re
import sqlite3
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import retry_signals
import rsi
import rsi_feedback
from public_length_pairs import extract
from public_source_index import citation_urls
from retry_yield import read_events, scored_versions

CONTROL_QUERY = (
    "Look for a primary record that could confirm or contradict the original author's factual claim. "
    "Use the claim's own terms and language to construct the searches."
)
RECORD_QUERY = (
    "Look for a primary record that could confirm or contradict the original author's factual claim. "
    "Use the vocabulary the record's publisher would use, including an official name or a local-language "
    "term when identifiable. Do not assume a discrepancy."
)
RETRY_OUTCOMES = {"NOT ENOUGH EVIDENCE", "DRAFT FAILED EVIDENCE CHECK", "nonpositive"}


def eligible_posts(db, trial):
    return {
        r[0]
        for r in db.execute(
            """SELECT post FROM work WHERE mode=:work AND retry_at IS NULL
           EXCEPT SELECT post FROM submissions WHERE mode='test'
           EXCEPT SELECT post FROM pairs WHERE generation=:gen
           EXCEPT SELECT post FROM quality_assignments WHERE mode='test' AND generation=:gen
           EXCEPT SELECT post FROM research_trait_cases WHERE model=:model
           EXCEPT SELECT post FROM revision_pilot_inputs WHERE model=:model
           EXCEPT SELECT post FROM revision_pilot WHERE model=:model
           EXCEPT SELECT post FROM author_context_trials WHERE model=:model
           EXCEPT SELECT post FROM score_retry_cases WHERE model=:model""",
            {
                "work": "test/" + trial.model,
                "gen": trial.generation,
                "model": trial.model,
            },
        )
    }


def write(
    path, name, trial, sample, guidance, lead_instruction, seed, eligible, excluded
):
    if not re.fullmatch("[a-z][a-z0-9_]{0,63}", name):
        raise ValueError("Invalid trial name")
    data = {
        "version": 1,
        "name": name,
        "model": trial.model,
        "generation": trial.generation,
        "base_policy": trial.serving_policy,
        "guidance": guidance,
        "lead_instruction": lead_instruction,
        "seed": seed,
        "eligible": eligible,
        "excluded": excluded,
        "posts": sample,
    }
    save_plan(path, data)


def save_plan(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(mode="w", dir=path.parent) as f:
        json.dump(data, f)
        f.flush()
        os.link(f.name, path)


def query_plan(db, model, log, path, limit, seed):
    trial = rsi.latest_trial(db, model)
    if trial is None:
        raise ValueError("No qualification policy for this model")
    eligible = eligible_posts(db, trial)
    first = {}
    batch_model = None
    for row in read_events(log):
        if row.get("event") == "started":
            batch_model = row.get("model")
        elif row.get("event") == "batch":
            batch_model = row.get("model", batch_model)
        if (
            row.get("event") == "draft_attempt"
            and row.get("mode") == "test"
            and (row.get("research_model") or batch_model) == model
            and row.get("stage") == "initial"
            and row.get("post_id") in eligible
        ):
            first.setdefault(row["post_id"], row["outcome"])
    pool = [p for p, outcome in first.items() if outcome in RETRY_OUTCOMES]
    chosen = sorted(
        pool, key=lambda p: sha256((seed + "/draw/" + p).encode()).digest()
    )[:limit]
    if not any(n >= 2 for n in Counter(first[p] for p in chosen).values()):
        raise ValueError(
            "No initial outcome group contains enough posts for both procedures"
        )
    data = {
        "version": 2,
        "name": "record_terms_v1",
        "model": model,
        "generation": trial.generation,
        "base_policy": trial.serving_policy,
        "seed": seed,
        "eligible": len(pool),
        "control_query": CONTROL_QUERY,
        "candidate_query": RECORD_QUERY,
        "posts": {p: first[p] for p in chosen},
    }
    save_plan(path, data)
    return {
        "eligible": len(pool),
        "chosen": len(chosen),
        "first_outcomes": dict(Counter(data["posts"].values())),
    }


def register(db, model, path, log):
    data = json.loads(path.read_text())
    name = data["name"]
    if (
        data["version"] not in (1, 2, 3)
        or data["model"] != model
        or not re.fullmatch("[a-z][a-z0-9_]{0,63}", name)
    ):
        raise ValueError("Invalid qualification plan")
    if db.execute(
        "SELECT 1 FROM qualification_plan_setup WHERE model=? AND name=?", (model, name)
    ).fetchone():
        return name
    trial = rsi.latest_trial(db, model)
    if (
        not trial
        or trial.generation != data["generation"]
        or trial.serving_policy != data["base_policy"]
    ):
        raise ValueError("Qualification plan no longer matches the serving policy")
    base = rsi.ResearchStrategy.decode(trial.serving_policy)
    query_trial = data["version"] == 2
    signal_trial = data["version"] == 3
    if signal_trial:
        control = base
        candidate = rsi.ResearchStrategy.decode(data["candidate"])
        changed = {k for k in vars(base) if getattr(base, k) != getattr(candidate, k)}
        if changed != {data["dimension"]} or data["dimension"] not in rsi_feedback.DIMENSIONS:
            raise ValueError("The retry-signal design must change its single declared field")
    elif query_trial:
        control = replace(base, search_recipe=data["control_query"])
        candidate = replace(base, search_recipe=data["candidate_query"])
        if (
            not all(s.search_recipe.strip() for s in (control, candidate))
            or control == candidate
        ):
            raise ValueError("A query trial needs two distinct search recipes")
    else:
        control = replace(base, instruction=base.instruction + "\n" + data["guidance"])
        candidate = replace(
            control, instruction=control.instruction + "\n" + data["lead_instruction"]
        )
    scores = scored_versions(read_events(log))
    # Recheck eligibility in the writer transaction, as work may advance after the draw.
    with db:
        db.execute(
            "INSERT INTO qualification_plan_setup VALUES(?,?,?,?,?,?,?)",
            (
                model,
                name,
                trial.generation,
                control.encode(),
                candidate.encode(),
                data["eligible"],
                data.get("excluded", 0),
            ),
        )
        rows = sorted(
            data["posts"],
            key=lambda p: sha256((data["seed"] + "/arm/" + p).encode()).digest(),
        )
        eligible = retry_signals.eligible_posts(db, trial) if signal_trial else eligible_posts(db, trial)
        assigned = Counter()
        for pid in rows:
            entry = data["posts"][pid]
            if signal_trial:
                if entry not in retry_signals.TRIAL_GROUPS:
                    raise ValueError("Unknown historical retry signal")
                stratum, candidate_arm, links = entry, "designed", []
            elif query_trial:
                if entry not in RETRY_OUTCOMES:
                    raise ValueError("Invalid initial research outcome")
                stratum, candidate_arm, links = entry, "record_terms", []
            else:
                if not 1 <= len(entry) <= 3 or any(
                    citation_urls(u) != [u] for u in entry
                ):
                    raise ValueError("Invalid source trial entry")
                stratum, candidate_arm, links = "", "sources", entry
            if not pid.isdecimal():
                raise ValueError("Invalid post ID")
            if pid not in eligible:
                continue
            arm = ("control", candidate_arm)[assigned[stratum] % 2]
            if signal_trial:
                arm = stratum + "_" + arm
            assigned[stratum] += 1
            hashes = [h for _, _, h in scores.get(pid, [])]
            db.execute(
                "INSERT INTO research_trait_cases(model,post,arm,prior_hashes) VALUES(?,?,?,?)",
                (model, pid, arm, json.dumps(hashes)),
            )
            db.execute(
                "INSERT INTO qualification_plan_inputs(model,post,name,links) VALUES(?,?,?,?)",
                (model, pid, name, json.dumps(links)),
            )
    return name


def links_for(db, model, post):
    row = db.execute(
        "SELECT links FROM qualification_plan_inputs WHERE model=? AND post=?",
        (model, post),
    ).fetchone()
    return json.loads(row[0]) if row else []


def policy_for(trial, arm, links):
    if arm in {"detail", "record_terms"} or arm.endswith("_designed"):
        return trial.challenger
    if arm == "sources":
        strategy = rsi.ResearchStrategy.decode(trial.challenger)
        return replace(
            strategy, instruction=strategy.instruction + "\n" + json.dumps(links)
        ).encode()
    return trial.incumbent


def finish(db, model, pid, draft):
    if draft.note:
        _, urls = extract(draft.note.note_text)
        if urls:
            hosts = {(urlsplit(url).hostname or "").lower().removeprefix("www.").rstrip(".") for url in urls}
            db.execute("UPDATE qualification_plan_inputs SET verified_host_count=? WHERE model=? AND post=?",
                       (len(hosts),model,pid))
    links = links_for(db, model, pid) or draft.research_urls
    if links and draft.note:
        cited = bool(
            set(citation_urls(draft.note.note_text)).intersection(
                citation_urls(" ".join(links))
            )
        )
        db.execute(
            "UPDATE qualification_plan_inputs SET cited=max(cited,?) WHERE model=? AND post=?",
            (int(cited), model, pid),
        )


def query_results(db, log):
    """Link each completed assignment's own retrieval trace to the exact submitted text."""
    cases = {}
    for model, name, gen, post, arm, control, candidate, outcome, digest, grade in db.execute(
        """SELECT i.model,i.name,p.generation,i.post,c.arm,p.control,p.candidate,c.outcome,
                  s.receipt_digest,q.value
           FROM qualification_plan_inputs i JOIN qualification_plan_setup p USING(model,name)
           JOIN research_trait_cases c USING(model,post)
           LEFT JOIN submissions s ON s.post=i.post AND s.mode='test' AND s.stage='confirmed'
                AND s.arm=('research_trait/'||i.name||'/'||c.arm)
                AND s.generation=p.generation AND s.draft_digest=s.receipt_digest
           LEFT JOIN official_quality q ON q.post=s.post AND q.mode=s.mode
           WHERE EXISTS (SELECT 1 FROM qualification_plan_inputs j JOIN research_trait_cases a
               USING(model,post) WHERE j.model=i.model AND j.name=i.name AND a.arm='record_terms')"""
    ):
        policy = control if arm == "control" else candidate
        policy_id = sha256(policy.encode()).hexdigest()[:12]
        cases[model, gen, post, policy_id] = (model, name, arm, outcome, digest, grade)
    traces = {}
    batch = None
    for row in read_events(log) if cases and log.is_file() else ():
        event = row.get("event")
        if event == "started":
            batch = None
        elif event == "batch":
            batch = (row.get("model"), row.get("generation")) if (
                row.get("mode") == "test" and row.get("phase") == "research_trait"
            ) else None
        elif batch and event == "draft_attempt" and row.get("mode") == "test" and row.get("stage") == "initial":
            key = (*batch, row.get("post_id"), row.get("policy_id"))
            if key in cases and row.get("outcome") == cases[key][3] and row.get("research_model") == batch[0]:
                traces[key] = row
    result = {}
    for key, (model, name, arm, outcome, receipt, grade) in cases.items():
        group = result.setdefault(model, {}).setdefault(name, {}).setdefault(arm, {"assigned": 0, "routes": {}})
        group["assigned"] += 1
        if outcome is None:
            continue
        row = traces.get(key, {})
        counts = row.get("preliminary_queries", {})
        urls = row.get("preliminary_source_urls")
        if not row or urls is None:
            route = "missing_trace"
        elif counts and counts["planned"] != counts["completed"]:
            route = "incomplete_search"
        elif urls > 0:
            route = "returned_source"
        elif counts:
            route = "queries_without_source" if counts["planned"] else "no_queries_planned"
        elif outcome == "error":
            route = "unknown_after_error"
        else:
            route = "no_source_query_count_unknown"
        stages = group["routes"].setdefault(route, Counter())
        stages.update(
            posts=1, drafted=int(bool(row.get("draft_hash"))), verified=int(row.get("verified") is True),
            x_positive=int(outcome == "positive"), errors=int(outcome == "error"),
            exact_receipt=int(bool(receipt and receipt == row.get("draft_hash"))),
            exact_three_high=int(bool(receipt and receipt == row.get("draft_hash") and grade == 1)),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Freeze a qualification comparison of post wording vs primary-record search terms."
    )
    parser.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    parser.add_argument("--log", type=Path, default=Path(".run/competition.jsonl"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--posts", type=int, choices=range(2, 501), default=48, metavar="2..500"
    )
    parser.add_argument("--seed", default="record-terms-v1")
    args = parser.parse_args()
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        print(
            json.dumps(
                query_plan(db, args.model, args.log, args.output, args.posts, args.seed)
            )
        )
