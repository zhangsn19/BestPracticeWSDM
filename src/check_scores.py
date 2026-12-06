"""
List every test-mode note this writer has submitted and the evaluator scores for each.

uv run src/check_scores.py
uv run src/check_scores.py --json > scores.json

Pages through GET /2/notes/search/notes_written (test_mode=true) until there are no more
results, prints one block per note, then a count of score buckets per evaluator.
"""

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from typing import Dict, List

from cnapi.xurl_util import check_xurl_ready, run_xurl
import dotenv


def get_all_test_notes_written() -> List[Dict]:
    return get_notes_written(test_mode=True)


def get_notes_written(test_mode: bool) -> List[Dict]:
    notes: List[Dict] = []
    pagination_token = None
    fields = "id,info,status,test_result" if test_mode else "id,info,status,scoring_status"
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


def _evaluation_outcomes(note: Dict) -> List[Dict]:
    return (note.get("test_result") or {}).get("evaluation_outcome") or []


def print_report(notes: List[Dict]) -> None:
    print(f"{len(notes)} test-mode notes written\n")
    buckets: Dict[str, Counter] = defaultdict(Counter)
    for note in notes:
        info = note.get("info") or {}
        print(f"Note {note.get('id')}  post {info.get('post_id')}  status {note.get('status')}")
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
            print(f"  {evaluator}: " + ", ".join(f"{b}={n}" for b, n in counts.most_common()))
    pending = sum(1 for note in notes if not _evaluation_outcomes(note))
    if pending:
        print(f"  {pending} notes have no evaluator results yet")


if __name__ == "__main__":
    dotenv.load_dotenv()
    parser = argparse.ArgumentParser(description="Show evaluator scores for test-mode notes.")
    parser.add_argument("--json", action="store_true", help="Print the raw notes as JSON")
    args = parser.parse_args()
    xurl_problem = check_xurl_ready()
    if xurl_problem:
        sys.exit(xurl_problem)
    try:
        notes = get_all_test_notes_written()
    except subprocess.CalledProcessError as e:
        sys.exit(
            "Could not fetch your notes. The X API said:\n"
            + ((e.stdout or "") + (e.stderr or "")).strip()
            + "\n\nCheck that xurl is logged in with OAuth 2.0 (`xurl auth status`, README step A.1) and that your account is "
            "enrolled as an AI Note Writer (README step 2.2)."
        )
    if args.json:
        print(json.dumps(notes, indent=2))
    else:
        print_report(notes)
