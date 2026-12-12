"""Offline K-means on sampled X originals. Requires scikit-learn only for fitting."""

import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from sklearn.cluster import KMeans
from scipy.stats import fisher_exact
from post_cohorts import SIGNALS, features, prose

DAY = 86_400_000


def day_ms(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp() * 1000)


def sample(root, cutoff):
    notes = json.loads((root / "posts.json").read_text())
    status = json.loads((root / "status.json").read_text())
    counts = Counter()
    records = []
    seen = set()
    for index, line in enumerate((root / "texts.jsonl").read_text(encoding="utf8").splitlines()):
        row = json.loads(line)
        pid = row["id"]
        if pid in seen:
            continue
        seen.add(pid)
        if "error" in row:
            counts[str(row["error"])] += 1
            continue
        at = (int(pid) >> 22) + 1288834974657
        if at + 4 * DAY > cutoff:
            counts["immature"] += 1
            continue
        if not all(n in status for n in notes[pid]):
            counts["missing"] += 1
            continue
        if len(prose(row["text"])) < 12:
            counts["short"] += 1
            continue
        good = 0
        current = 0
        for nid in notes[pid]:
            created, first, when, now = status[nid]
            good += first == "CURRENTLY_RATED_HELPFUL" and 0 <= when - created <= 3 * DAY
            current += now == "CURRENTLY_RATED_HELPFUL"
        records.append((at, row["text"], good, len(notes[pid]), current, index >= 5000))
    print("sample", len(seen), counts)
    return sorted(records)


def summarize(rows):
    return dict(posts=len(rows), hit=sum(r[2] > 0 for r in rows), notes=sum(r[3] for r in rows),
                helpful=sum(r[2] for r in rows), multiple=sum(r[2] > 1 for r in rows),
                current=sum(r[4] for r in rows))


def main(root):
    population = sample(root, day_ms("2026-12-09"))
    rows = [r for r in population if not r[5]]
    train = [r for r in rows if r[0] < day_ms("2026-11-25")]
    prior = {prose(r[1]).casefold() for r in train}
    later = [r for r in rows if r[0] >= day_ms("2026-11-29") and prose(r[1]).casefold() not in prior]
    model = KMeans(n_clusters=9, random_state=42, n_init=30)
    model.fit([features(r[1]) for r in train])
    report = []
    for center in model.cluster_centers_:
        report.append({"center": [round(float(x), 8) for x in center]})
    for name, group in [("all", rows), ("train", train), ("later", later), ("monthly", population)]:
        print(name, summarize(group))
        labels = model.predict([features(r[1]) for r in group])
        for k, item in enumerate(report):
            item[name] = summarize([r for r, label in zip(group, labels) if label == k])
    baseline = summarize(train)
    check = summarize(later)
    train_rate = baseline["hit"] / baseline["posts"]
    for k, item in enumerate(report):
        early, late = item["train"], item["later"]
        smoothed = (early["hit"] + 50 * train_rate) / (early["posts"] + 50)
        item["candidate"] = early["posts"] >= 60 and smoothed >= train_rate + 0.03
        item["confirmed"] = (
            item["candidate"] and late["posts"] >= 30
            and late["hit"] / late["posts"] > check["hit"] / check["posts"]
            and late["helpful"] / late["notes"] > check["helpful"] / check["notes"]
        )
        print(k, {s: round(v, 2) for s, v in zip(SIGNALS, item["center"]) if v > 0.22},
              *[f'{item[g]["hit"]}/{item[g]["posts"]}' for g in ("train", "later")], item["all"])
    # Test the single numeric-cluster hypothesis on unseen IDs and unseen normalized text.
    seen = {prose(r[1]).casefold() for r in rows}
    independent = []
    for row in population:
        key = prose(row[1]).casefold()
        if row[5] and key not in seen:
            independent.append(row)
            seen.add(key)
    numeric = model.predict([[int(name == "number") for name in SIGNALS]])[0]
    labels = model.predict([features(r[1]) for r in independent])
    target = summarize([r for r, label in zip(independent, labels) if label == numeric])
    others = summarize([r for r, label in zip(independent, labels) if label != numeric])
    table = [[g["hit"], g["posts"] - g["hit"]] for g in (target, others)]
    p = float(fisher_exact(table, alternative="greater").pvalue)
    active = (min(target["posts"], others["posts"]) >= 100 and p <= 0.05
              and target["helpful"] * others["notes"] > others["helpful"] * target["notes"])
    print("replication", numeric, target, others, p, active)
    result = dict(signals=list(SIGNALS), clusters=report, numeric=int(numeric), active=active,
                  total=summarize(population),
                  replication=dict(target=target, others=others, p=p))
    (root / "clusters.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
