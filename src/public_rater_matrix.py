"""Describe observed reader/Note edges and validate a local one-factor fit on held-out ballots."""

import argparse
import json
import random
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean, quantiles
from zipfile import ZipFile

from public_writer_cohorts import prolific, read_ballots, split_cohort

LEVEL = {"HELPFUL": 1.0, "SOMEWHAT_HELPFUL": 0.5, "NOT_HELPFUL": 0.0}


def enrollment(target, paths):
    keys = {p.encode(): p for p in target}
    data = {}
    for path in paths:
        with ZipFile(path) as archive, archive.open(path.stem + ".tsv") as stream:
            header = stream.readline().decode("utf-8-sig").strip().split("\t")
            cols = [
                header.index(s)
                for s in ("participantId", "modelingPopulation", "modelingGroup")
            ]
            for line in stream:
                row = line.rstrip(b"\r\n").split(b"\t", max(cols) + 1)
                if row[cols[0]] in keys:
                    data[keys[row[cols[0]]]] = (
                        row[cols[1]].decode(),
                        row[cols[2]].decode(),
                    )
    return data


def fitted(edges):
    """Fit additive ridge effects, then a rank-one approximation to their residuals."""
    by_user, by_note = defaultdict(list), defaultdict(list)
    for u, n, y in edges:
        by_user[u].append((n, y))
        by_note[n].append((u, y))
    mu = mean(y for _, _, y in edges)
    user_bias, note_bias = defaultdict(float), defaultdict(float)
    for _ in range(12):
        for u, items in by_user.items():
            user_bias[u] = sum(y - mu - note_bias[n] for n, y in items) / (
                len(items) + 4
            )
        for n, items in by_note.items():
            note_bias[n] = sum(y - mu - user_bias[u] for u, y in items) / (
                len(items) + 4
            )
    rng = random.Random(20261212)
    nf = {n: rng.uniform(-0.25, 0.25) for n in sorted(by_note)}
    uf = {}
    for _ in range(30):
        for u, items in by_user.items():
            uf[u] = sum(
                nf[n] * (y - mu - user_bias[u] - note_bias[n]) for n, y in items
            ) / (2 + sum(nf[n] ** 2 for n, _ in items))
        for n, items in by_note.items():
            nf[n] = sum(
                uf[u] * (y - mu - user_bias[u] - note_bias[n]) for u, y in items
            ) / (2 + sum(uf[u] ** 2 for u, _ in items))
    anchor = max(by_note, key=lambda n: (len(by_note[n]), n))
    if nf[anchor] < 0:
        uf = {u: -v for u, v in uf.items()}
        nf = {n: -v for n, v in nf.items()}
    return mu, user_bias, note_bias, uf, nf


def matrix(cohort, ballots, members):
    notes, train, test, _, start = split_cohort(cohort)
    leaders = set(prolific(train, 30)[:3])
    ours = {n["pid"] for n in notes.values() if n["team"]}
    early = {n["id"] for n in train if n["pid"] not in ours}
    fit, check = [], []
    total_degrees = Counter()
    for (n, u), level in sorted(ballots.items()):
        total_degrees[u] += 1
        if n in early and level in LEVEL:
            heldout = (
                int.from_bytes(sha256((u + "|" + n).encode()).digest()[:8], "big") % 5
                == 0
            )
            (check if heldout else fit).append((u, n, LEVEL[level]))
    mu, ub, nb, uf, nf = fitted(fit)
    degree_u = Counter(u for u, _, _ in fit)
    degree_n = Counter(n for _, n, _ in fit)
    enough = {u for u, v in degree_u.items() if v >= 5}
    thresholds = (
        quantiles([uf[u] for u in enough], n=3, method="inclusive")
        if len(enough) >= 3
        else None
    )

    def validate(edges):
        loss = [0.0, 0.0]
        for u, n, y in edges:
            base = mu + ub[u] + nb[n]
            for j, pred in enumerate((base, base + uf[u] * nf[n])):
                loss[j] += (y - min(1.0, max(0.0, pred))) ** 2
        return {
            "ballots": len(edges),
            "mse": [l / len(edges) for l in loss] if edges else [],
        }

    warm = [e for e in check if e[0] in uf and e[1] in nf]
    dense = [e for e in warm if e[0] in enough and degree_n[e[1]] >= 5]
    g = {
        "team_all": {n for n, v in notes.items() if v["team"]},
        "team_later": {n for n, v in notes.items() if v["team"] and v["at"] >= start},
        "leaders_later": {n["id"] for n in test if n["writer"] in leaders},
        "others_later": {n["id"] for n in test if n["writer"] not in leaders},
    }
    out = {}
    for name, ids in g.items():
        users = {u for n, u in ballots if n in ids}
        factors = [uf[u] for u in users & enough] if thresholds else []
        bands = Counter(1 + sum(x > t for t in thresholds) for x in factors)
        model_groups = Counter(members[u][1] for u in users if u in members)
        out[name] = {
            "notes": len(ids),
            "raters": len(users),
            "matrix_degree": dict(
                Counter(
                    "1"
                    if total_degrees[u] == 1
                    else "2–4"
                    if total_degrees[u] < 5
                    else "5+"
                    for u in users
                )
            ),
            "enrollment_matched": sum(u in members for u in users),
            "modeling_population": dict(
                Counter(members[u][0] for u in users if u in members)
            ),
            "most_common_modeling_groups": model_groups.most_common(5),
            "local_score_eligible": len(factors),
            "local_thirds": dict(bands),
        }
    return {
        "raters": len(total_degrees),
        "notes": len(notes),
        "cells": len(notes) * len(total_degrees),
        "observed_edges": len(ballots),
        "train_edges": len(fit),
        "early_validation_edges": len(check),
        "warm": validate(warm),
        "dense": validate(dense),
        "eligible_early_raters": len(enough),
        "cohorts": out,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--enrollment", type=Path, nargs="+", required=True)
    p.add_argument("--rating-shards", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    c = json.loads((a.directory / "note-cohort.json").read_text())
    from public_writer_cohorts import verified_shards

    votes = read_ballots(
        split_cohort(c)[0], verified_shards(a.directory, a.rating_shards)
    )
    enrolled = enrollment({u for _, u in votes}, a.enrollment)
    a.output.write_text(json.dumps(matrix(c, votes, enrolled), indent=2) + "\n")


if __name__ == "__main__":
    main()
