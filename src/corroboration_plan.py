"""Freeze a qualification comparison of targeted corroboration after an earlier research failure."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import retry_signals
import rsi
from research_plan import save_plan

NAME = "independent_corroboration_v1"
GUIDANCE = (
    "Identify the particular part of the original claim on which a correction depends. "
    "When a single source leaves a material point unresolved, look for a second independently "
    "originated record that tests that point. Check its date, attribution and relationship to "
    "the first record. Cite a second source only if it supports a distinct fact needed to "
    "understand the correction. One sufficient source is enough. Abstain when the evidence "
    "does not materially change interpretation or sources conflict without resolution."
)


def freeze(db, model, log, evidence, output):
    trial = rsi.latest_trial(db, model)
    if not trial:
        raise ValueError("Missing qualification trial")
    eligible = retry_signals.eligible_posts(db, trial)
    _, signals = retry_signals.history(db, model, log)
    by_signal = defaultdict(list)
    for post in eligible:
        if signals.get(post) in retry_signals.TRIAL_GROUPS:
            by_signal[signals[post]].append(post)
    chosen = {}
    for s, ids in by_signal.items():
        ordered = sorted(
            ids, key=lambda p: sha256((NAME + "/draw/" + p).encode()).digest()
        )
        n = min(len(ordered), 16)
        chosen.update((p, s) for p in ordered[: n - n % 2])
    if not chosen:
        raise ValueError("No complete pair in an eligible historical stratum")
    report = json.loads(evidence.read_text())
    directions = {p: report[p]["all"]["balanced"] for p in ("earlier", "later")}
    if any(d["more_hosts_crh"] <= d["fewer_hosts_crh"] for d in directions.values()):
        raise ValueError(
            "The two completed archival comparisons do not support this hypothesis"
        )
    base = rsi.ResearchStrategy.decode(trial.serving_policy)
    plan = {
        "version": 3,
        "name": NAME,
        "model": model,
        "generation": trial.generation,
        "base_policy": trial.serving_policy,
        "candidate": replace(
            base, instruction=(base.instruction + "\n" + GUIDANCE).strip()
        ).encode(),
        "dimension": "instruction",
        "seed": NAME,
        "eligible": sum(map(len, by_signal.values())),
        "hypothesis": "Seeking independent evidence for a specific unresolved point can improve three-High yield per assignment. Archived host-count comparisons motivate a qualification trial.",
        "archived_observation": directions,
        "posts": chosen,
    }
    save_plan(output, plan)
    return {"assigned": dict(Counter(chosen.values())), "eligible": plan["eligible"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    parser.add_argument("--log", type=Path, default=Path(".run/competition.jsonl"))
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        print(
            json.dumps(
                freeze(db, args.model, args.log, args.evidence, args.output), indent=2
            )
        )
