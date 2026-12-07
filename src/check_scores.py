"""Read official qualification grades or public ratings and citations for this writer.

uv run src/check_scores.py
uv run src/check_scores.py --json
uv run src/check_scores.py --public
"""

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime

import dotenv

from cnapi.xurl_util import check_xurl_ready, run_xurl
from quality import rating_label, rating_reasons, receipt_status


def get_all_test_notes_written() -> list[dict]:
    return get_notes_written(test_mode=True)


def get_notes_written(test_mode: bool) -> list[dict]:
    notes: list[dict] = []
    pagination_token = None
    fields = (
        "id,info,status,test_result" if test_mode else "id,info,status,scoring_status"
    )
    while True:
        path = (
            "/2/notes/search/notes_written"
            f"?test_mode={str(test_mode).lower()}"
            "&max_results=100"
            f"&note.fields={fields}"
        )
        if pagination_token:
            path += f"&pagination_token={pagination_token}"
        resp = run_xurl(["xurl", path])
        notes.extend(resp.get("data", []))
        pagination_token = (resp.get("meta") or {}).get("next_token")
        if not pagination_token:
            return notes


def _evaluation_outcomes(note: dict) -> list[dict]:
    return (note.get("test_result") or {}).get("evaluation_outcome") or []


def public_report(notes):
    from public_length_pairs import extract

    unique = {str(n["id"]): n for n in notes}
    rows = []
    counts = Counter()
    fields = {"helpful_count", "somewhat_helpful_count", "not_helpful_count"}
    for nid in sorted(unique, key=int, reverse=True):
        note = unique[nid]
        status = rating_label(receipt_status(note)) or "unknown"
        counts[status] += 1
        groups = rating_reasons([note])["groups"]
        models = defaultdict(list)
        for g in groups:
            models[g["rating_model"]].append(g)
        totals = {}
        for model, buckets in models.items():
            complete = len(buckets) == 3 and all(
                b["notes_reporting_bucket"] == 1
                and fields == b["votes"].keys()
                and all(v >= 0 for v in b["votes"].values())
                for b in buckets
            )
            total = sum(sum(b["votes"].values()) for b in buckets) if complete else None
            totals[model] = total if total is not None and total <= 500 else None
        text = (note.get("info") or {}).get("text")
        rows.append(
            {
                "note_id": nid,
                "status": status,
                "scoring_access": (note.get("scoring_status") or {}).get("has_access"),
                "reported_recent_ratings_per_model": totals,
                "rater_buckets": groups,
                "cited_urls": list(extract(text)[1]) if text is not None else None,
            }
        )
    return {
        "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "confirmed_notes": len(unique),
        "statuses": dict(counts),
        "notes": rows,
        "rating_scope": "Up to the most recent 500 ratings per note. Totals require all counts in all three rater buckets of one model. Different models can include the same ratings.",
        "note_factor": "The notes_written schema reports rater buckets and does not expose the note's own factor.",
    }


def print_report(notes: list[dict]) -> None:
    print(f"{len(notes)} test-mode notes written\n")
    buckets: dict[str, Counter] = defaultdict(Counter)
    for note in notes:
        info = note.get("info") or {}
        print(
            f"Note {note.get('id')}  post {info.get('post_id')}  status {note.get('status')}"
        )
        print(f"  {info.get('text', '')}")
        outcomes = _evaluation_outcomes(note)
        if not outcomes:
            print("  (no evaluator results yet)")
        for outcome in outcomes:
            # Some older notes have an evaluator entry with no score bucket.
            bucket = outcome.get("evaluator_score_bucket", "(no score)")
            print(f"  {outcome['evaluator_type']}: {bucket}")
            buckets[outcome["evaluator_type"]][bucket] += 1
        print()

    if buckets:
        print("Summary")
        for evaluator, counts in sorted(buckets.items()):
            print(
                f"  {evaluator}: "
                + ", ".join(f"{b}={n}" for b, n in counts.most_common())
            )
    pending = sum(1 for note in notes if not _evaluation_outcomes(note))
    if pending:
        print(f"  {pending} notes have no evaluator results yet")


if __name__ == "__main__":
    dotenv.load_dotenv()
    parser = argparse.ArgumentParser(
        description="Show official Community Notes receipts."
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Show public statuses, recent ratings by scoring model and citations as JSON.",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print the raw notes as JSON"
    )
    args = parser.parse_args()
    xurl_problem = check_xurl_ready()
    if xurl_problem:
        sys.exit(xurl_problem)
    try:
        notes = get_notes_written(test_mode=not args.public)
    except subprocess.CalledProcessError as e:
        sys.exit(
            "Could not fetch your notes. The X API said:\n"
            + ((e.stdout or "") + (e.stderr or "")).strip()
            + "\n\nCheck that xurl is logged in with OAuth 2.0 (`xurl auth status`, README step A.1) and that your account is "
            "enrolled as an AI Note Writer (README step 2.2)."
        )
    if args.public:
        print(json.dumps(public_report(notes), indent=2))
    elif args.json:
        print(json.dumps(notes, indent=2))
    else:
        print_report(notes)
