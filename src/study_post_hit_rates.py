"""Compare 72-hour Note yields by pre-draft features, with post-level uncertainty."""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import norm
from post_cohorts import SIGNALS, features, prose
from study_post_cohorts import day_ms, DAY


def read_posts(root):
    posts = json.loads((root / "posts.json").read_text())
    status = json.loads((root / "status.json").read_text())
    seen = set()
    for line in (root / "texts.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        pid = row["id"]
        at = (int(pid) >> 22) + 1288834974657
        text = row.get("text", "")
        body = prose(text).casefold()
        if len(body) < 12 or body in seen or at + 4 * DAY > day_ms("2026-12-09"):
            continue
        if not all(n in status for n in posts[pid]):
            continue
        seen.add(body)
        wins = sum(first == "CURRENTLY_RATED_HELPFUL" and 0 <= when - created <= 3 * DAY
                   for created, first, when, _ in (status[n] for n in posts[pid]))
        flags = {k for k, v in zip(SIGNALS, features(text)) if v}
        flags.add("lang_" + row["lang"])
        flags.add("short" if len(body) < 80 else "medium" if len(body) < 180 else "long")
        if re.search(r"pic\.twitter\.com/", text, re.I):
            flags.add("media_link")
        if re.search(r"https?://", text, re.I):
            flags.add("url")
        if "#" in body:
            flags.add("hashtag")
        if "@" in body:
            flags.add("mention")
        if "!" in body:
            flags.add("exclamation")
        if re.search(r"\b(?:19|20)\d{2}\b", body):
            flags.add("year")
        yield at, flags, wins, len(posts[pid])


def stats(group):
    wins = np.array([r[2] for r in group])
    notes = np.array([r[3] for r in group])
    rate = wins.sum() / notes.sum()
    variance = np.sum((wins - rate * notes) ** 2) / notes.sum() ** 2
    return len(group), int((wins > 0).sum()), int(wins.sum()), int(notes.sum()), rate, variance


def main(root):
    rows = list(read_posts(root))
    print("Total", stats(rows))
    counts = Counter(f for r in rows for f in r[1])
    results = []
    for flag, count in counts.items():
        if min(count, len(rows) - count) < 100:
            continue
        result = {"feature": flag}
        for period, group in [
            ("full", rows),
            ("early", [r for r in rows if r[0] < day_ms("2026-11-25")]),
            ("late", [r for r in rows if r[0] >= day_ms("2026-11-29")]),
        ]:
            a = stats([r for r in group if flag in r[1]])
            b = stats([r for r in group if flag not in r[1]])
            delta = a[4] - b[4]
            se = np.sqrt(a[5] + b[5])
            if period == "full":
                result.update(posts=a[0], hit=a[1], crh=a[2], notes=a[3],
                              p=float(2 * norm.sf(abs(delta) / se)) if se else 1)
            result[period] = f"{a[2]}/{a[3]} ({a[4]:.2%})"
            result[period + "_others"] = f"{b[2]}/{b[3]} ({b[4]:.2%})"
        results.append(result)
    results.sort(key=lambda r: r["p"])
    for i, row in enumerate(results):
        row["holm"] = min(1, max(row["p"] * (len(results) - i), results[i-1]["holm"] if i else 0))
        print(row["feature"], row["full"], row["early"], row["late"], round(row["holm"], 5))
    with (root / "post_rates.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
