"""Freeze a pre-registered URL retrieval trial for the single qualification writer."""

import json
import os
import re
from dataclasses import replace
from hashlib import sha256
from tempfile import NamedTemporaryFile

import rsi
from public_source_index import citation_urls
from retry_yield import read_events, scored_versions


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
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(mode="w", dir=path.parent) as f:
        json.dump(data, f)
        f.flush()
        os.link(f.name, path)


def register(db, model, path, log):
    data = json.loads(path.read_text())
    name = data["name"]
    if (
        data["version"] != 1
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
                data["excluded"],
            ),
        )
        rows = sorted(
            data["posts"],
            key=lambda p: sha256((data["seed"] + "/arm/" + p).encode()).digest(),
        )
        for i, pid in enumerate(rows):
            links = data["posts"][pid]
            if (
                not pid.isdecimal()
                or not 1 <= len(links) <= 3
                or any(citation_urls(u) != [u] for u in links)
            ):
                raise ValueError("Invalid source trial entry")
            ok = db.execute(
                """SELECT 1 FROM work WHERE mode=:work AND post=:post AND retry_at IS NULL
               AND NOT EXISTS(SELECT 1 FROM submissions WHERE mode='test' AND post=:post)
               AND NOT EXISTS(SELECT 1 FROM pairs WHERE generation=:gen AND post=:post)
               AND NOT EXISTS(SELECT 1 FROM quality_assignments WHERE mode='test' AND generation=:gen AND post=:post)
               AND NOT EXISTS(SELECT 1 FROM research_trait_cases WHERE model=:model AND post=:post)
               AND NOT EXISTS(SELECT 1 FROM revision_pilot_inputs WHERE model=:model AND post=:post)
               AND NOT EXISTS(SELECT 1 FROM revision_pilot WHERE model=:model AND post=:post)
               AND NOT EXISTS(SELECT 1 FROM author_context_trials WHERE model=:model AND post=:post)
               AND NOT EXISTS(SELECT 1 FROM score_retry_cases WHERE model=:model AND post=:post)""",
                {
                    "work": "test/" + model,
                    "gen": trial.generation,
                    "post": pid,
                    "model": model,
                },
            ).fetchone()
            if not ok:
                continue
            hashes = [h for _, _, h in scores.get(pid, [])]
            db.execute(
                "INSERT INTO research_trait_cases(model,post,arm,prior_hashes) VALUES(?,?,?,?)",
                (model, pid, ("control", "sources")[i % 2], json.dumps(hashes)),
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
    if arm == "detail":
        return trial.challenger
    if arm == "sources":
        strategy = rsi.ResearchStrategy.decode(trial.challenger)
        return replace(
            strategy, instruction=strategy.instruction + "\n" + json.dumps(links)
        ).encode()
    return trial.incumbent


def finish(db, model, pid, draft):
    links = links_for(db, model, pid)
    if links and draft.note:
        cited = bool(set(citation_urls(draft.note.note_text)).intersection(links))
        db.execute(
            "UPDATE qualification_plan_inputs SET cited=max(cited,?) WHERE model=? AND post=?",
            (int(cited), model, pid),
        )
