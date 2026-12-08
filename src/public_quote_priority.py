"""Test whether including the quoted post improves research-slot selection on reader outcomes."""

import argparse
import json
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path

from dotenv import load_dotenv

from public_post_priority import PROMPT, triage
from public_priority_ties import ERRORS
from public_rating_landmarks import archived_transitions
from rating_lag import statuses
from research_plan import save_plan
from source_history import periods
from train_public_post_priority import archive_sample, original_inputs


def freeze(snapshot, offset, limit, notes, history, enrollment):
    bounds = periods(snapshot)
    _, sample = archive_sample(notes, history, enrollment, bounds, offset + limit)
    rows = sample[offset:]
    if len(rows) < 2:
        raise ValueError("Need at least two available posts after offset")
    originals = original_inputs([r.post for r in rows], include_quote_text=True)
    transitions = archived_transitions(statuses(history), {r.note: r.at for r in rows})
    labels = {
        n: label == "CRH" and hours <= 72
        for n, (label, hours) in transitions.items()
        if label != "unknown"
    }
    quotes = [
        {
            "post": r.post,
            "note": r.note,
            "at": r.at,
            "label": labels.get(r.note),
            "original": originals[r.post],
        }
        for r in rows
        if originals.get(r.post, {}).get("quotes_a_post")
    ]
    return {
        "snapshot": snapshot.isoformat(),
        "offset": offset,
        "sampled": len(rows),
        "readable": len(originals),
        "middle": (bounds[2] + bounds[3]) // 2,
        "quotes": quotes,
        "frozen": datetime.now(UTC).isoformat(),
    }


def score(originals, model, cache, *, cached_only=False):
    cache.execute(
        "CREATE TABLE IF NOT EXISTS grades(digest TEXT PRIMARY KEY,level INTEGER NOT NULL)"
    )
    known = dict(cache.execute("SELECT digest,level FROM grades"))
    ids = {arm: {} for arm in ("original", "repeat", "with_quote")}
    jobs = {arm: [] for arm in ids}
    for pid, original in originals.items():
        base = {k: v for k, v in original.items() if k != "quoted_post_text"}
        for arm, keys in ids.items():
            payload = original if arm == "with_quote" else base
            # A missing parent leaves the treatment at the first original-only verdict.
            if not original.get("quoted_post_text") and arm == "with_quote":
                keys[pid] = ids["original"][pid]
                continue
            key = sha256(
                json.dumps([PROMPT, model, arm, pid, payload], sort_keys=True).encode()
            ).hexdigest()
            keys[pid] = key
            if key not in known and not cached_only:
                jobs[arm].append((key, payload))
    # Separate the arms for one post across calls so its control cannot see its quote.
    batches = []
    for pending in jobs.values():
        pending.sort(key=lambda r: r[0])
        batches.extend(pending[i : i + 8] for i in range(0, len(pending), 8))
    batches.sort(key=lambda batch: batch[0][0])

    def grade(batch):
        try:
            return list(
                zip(
                    (r[0] for r in batch),
                    triage([r[1] for r in batch], model),
                    strict=True,
                )
            )
        except ERRORS:
            return []

    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(grade, batches):
            with cache:
                cache.executemany("INSERT OR IGNORE INTO grades VALUES(?,?)", result)
    known = dict(cache.execute("SELECT digest,level FROM grades"))
    return {
        arm: {p: known.get(k) for p, k in keys.items()} for arm, keys in ids.items()
    }


def quote_choices(a, b, grades):
    picks = {"fifo": a}
    missing = []
    for arm, levels in grades.items():
        x, y = levels[a["post"]], levels[b["post"]]
        if x is None or y is None:
            missing.append(arm)
        picks[arm] = b if x is not None and y is not None and y > x else a
    return picks, missing


def compare(rows, grades):
    rows = sorted(rows, key=lambda r: int(r["post"]))
    counts = Counter(
        posts=len(rows),
        pairs=len(rows) // 2,
        unpaired=len(rows) % 2,
        readable_parent=sum(bool(r["original"].get("quoted_post_text")) for r in rows),
    )
    common = Counter()
    deltas = {
        name: Counter()
        for name in ("quote_vs_original", "repeat_vs_original", "quote_vs_fifo")
    }
    for row in rows:
        p = row["post"]
        original = grades["original"][p]
        for arm in ("repeat", "with_quote"):
            level = grades[arm][p]
            if (
                row["original"].get("quoted_post_text")
                and original is not None
                and level is not None
            ):
                counts[arm + "_judge_comparisons"] += 1
                counts[arm + "_level_changes"] += int(original != level)
    for a, b in zip(rows[::2], rows[1::2]):
        picks, missing = quote_choices(a, b, grades)
        for arm in missing:
            counts[arm + "_fallback_missing_judge"] += 1
        if all(r["label"] is not None for r in picks.values()):
            common["pairs"] += 1
            for arm, row in picks.items():
                common[arm + "_crh"] += int(row["label"])
        for name, left, right in (
            ("quote_vs_original", "with_quote", "original"),
            ("repeat_vs_original", "repeat", "original"),
            ("quote_vs_fifo", "with_quote", "fifo"),
        ):
            c = deltas[name]
            p, q = picks[left], picks[right]
            if p is q:
                continue
            after, before = p["label"], q["label"]
            c.update(
                changed=1,
                net_lower=int(after is True) - int(before is not False),
                net_upper=int(after is not False) - int(before is True),
            )
            if after is not None and before is not None:
                c.update(
                    known_changes=1,
                    gains=int(after and not before),
                    losses=int(before and not after),
                )
    return {
        "coverage": counts,
        "all_selected_outcomes_known": common,
        "paired_differences": deltas,
    }


def report(data, grades, model):
    return {k: v for k, v in data.items() if k != "quotes"} | {
        "model": model,
        "quote_posts": len(data["quotes"]),
        "slices": {
            name: compare(
                [r for r in data["quotes"] if (r["at"] >= data["middle"]) == later],
                grades,
            )
            for name, later in (("earlier", False), ("later", True))
        },
        "endpoint": "First decisive status was CRH by 72h for the earliest timely sourced API Note on the post.",
        "method": "Pair consecutive readable quote posts within each slice. Compare arrival order, original text, an independent repeat of the same control, and original plus the linked quote text. Keep the earlier post on ties or incomplete grades. Missing parent text reuses the first control assessment. Compare every arm on the same known pairs and give paired bounds for missing outcomes.",
        "limits": "Chronological replay of posts other API writers annotated. Readers could use media unavailable to the text judge. Current reads exclude withheld and edited posts. The selected set can change when a model repeats an identical assessment.",
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--cohort",
        type=Path,
        required=True,
        help="Frozen private cohort; create from archive inputs on first use",
    )
    cli.add_argument("--model", required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    for name in ("notes", "status", "enrollment"):
        cli.add_argument("--" + name, nargs="+", type=Path)
    cli.add_argument("--snapshot", type=date.fromisoformat)
    cli.add_argument("--offset", type=int)
    cli.add_argument("--posts", type=int)
    args = cli.parse_args()
    load_dotenv()
    if args.cohort.exists():
        if any(
            v is not None
            for v in (
                args.snapshot,
                args.offset,
                args.posts,
                args.notes,
                args.status,
                args.enrollment,
            )
        ):
            cli.error("Existing cohort already fixes the date and sample")
        data = json.loads(args.cohort.read_text())
    else:
        if (
            not all([args.notes, args.status, args.enrollment, args.snapshot])
            or args.offset is None
            or args.offset < 0
            or args.posts is None
            or args.posts < 2
        ):
            cli.error(
                "New cohort needs a release, note/status/enrollment archives, offset and sample size"
            )
        data = freeze(
            args.snapshot,
            args.offset,
            args.posts,
            args.notes,
            args.status,
            args.enrollment,
        )
        save_plan(args.cohort, data)
    with closing(sqlite3.connect(args.cache)) as db:
        grades = score(
            {r["post"]: r["original"] for r in data["quotes"]}, args.model, db
        )
    args.output.write_text(
        json.dumps(report(data, grades, args.model), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
