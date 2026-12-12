"""Read official qualification grades or public ratings and citations for this writer.

uv run src/check_scores.py
uv run src/check_scores.py --json
uv run src/check_scores.py --public
"""

import argparse
import json
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.parse import urlsplit

import dotenv

from cnapi.xurl_util import check_xurl_ready, run_xurl
from public_count_rate import note_yield
from quality import public_status_history, rating_label, rating_reasons, receipt_status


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
    from public_rating_landmarks import note_timing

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
        info = note.get("info") or {}
        text = info.get("text")
        post_id = info.get("post_id") or note.get("post_id")
        rows.append(
            {
                "note_id": nid,
                "post_id": str(post_id) if post_id else None,
                **note_timing(nid),
                "status": status,
                "scoring_access": (note.get("scoring_status") or {}).get("has_access"),
                "reported_recent_ratings_per_model": totals,
                "rater_buckets": groups,
                "cited_urls": list(extract(text)[1]) if text is not None else None,
            }
        )
    from compete import START, END
    from quality import snowflake_timestamp

    current_yield = {
        "all_public_notes": note_yield(row["status"] for row in rows),
        "written_in_scoring_window": note_yield(
            row["status"] for row in rows if START <= snowflake_timestamp(row["note_id"]) < END
        ),
    }
    citations = [row["cited_urls"] for row in rows if row["cited_urls"] is not None]
    host_counts = Counter(host for urls in citations for host in {
        urlsplit(url).hostname.removeprefix("www.") for url in urls
    })
    return {
        "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "confirmed_notes": len(unique),
        "statuses": dict(counts),
        "current_crh_count_and_rate": current_yield,
        "notes": rows,
        "citation_summary": {
            "notes_with_text": len(citations),
            "notes_without_text": len(rows) - len(citations),
            "distinct_urls": len({url for urls in citations for url in urls}),
            "notes_by_distinct_url_count": dict(sorted(Counter(map(len, citations)).items())),
            "notes_citing_host": dict(sorted(host_counts.items(), key=lambda item: (-item[1], item[0]))),
        },
        "rating_scope": "Up to the most recent 500 ratings per note. Totals require all counts in all three rater buckets of one model. Different models can include the same ratings.",
        "archive_time_scope": "X retains a 48-hour release lag for Notes and ratings. These are earliest possible release times for the Note and each complete rating-age window. Dated releases can appear later.",
        "note_factor": "X returns rater buckets here. A Note's model-specific factor and intercept require scoring model output, such as coreNoteFactor1 and coreNoteIntercept in a dated scored_notes.tsv reconstruction.",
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
    parser.add_argument(
        "--history-db",
        type=Path,
        help="Include status changes observed by this account's formal writer from its competition database.",
    )
    parser.add_argument(
        "--rating-snapshot",
        type=date.fromisoformat,
        help="Join formal receipts to a dated X public download, YYYY-MM-DD (UTC).",
    )
    parser.add_argument("--audit-cited-profiles", action="store_true",
                        help="Fetch current bios from X for profile links matched to the author of another post cited by the same Note.")
    parser.add_argument("--leaderboard-team", metavar="EXACT_NAME",
                        help="Include the organizer's dated standings for this team in the public receipt report.")
    parser.add_argument("--enrollment-snapshot", type=date.fromisoformat, metavar="YYYY-MM-DD",
                        help="Match public receipts to a writer in cached X status and enrollment shards. "
                             "With --leaderboard-team, also check enrollment in the board's input release.")
    parser.add_argument("--fetch-enrollment", action="store_true",
                        help="Cache missing status or enrollment shard 00000 for this check, including the board's release.")
    parser.add_argument("--save-reader-feedback", action="store_true",
                        help="Save the dated aggregate for RSI beside the writer history database after a complete ratings scan.")
    parser.add_argument("--age-reference", type=Path,
                        help="Compare pending public Notes with an aggregate from public_rating_landmarks.py. With --history-db, its sibling public-rating-landmarks.json is used if available.")
    parser.add_argument(
        "--archive-root",
        type=Path,
        default=Path(".run/x-public-data"),
        help="Root containing dated YYYY/MM/DD archive directories.",
    )
    parser.add_argument(
        "--published-rating-shards",
        type=int,
        help="Number of ratings ZIPs on X's download list for that release. Omit if unknown.",
    )
    parser.add_argument(
        "--fetch-archive",
        action="append",
        default=[],
        metavar="RELATIVE_ZIP",
        help="Cache an official shard, e.g. noteRatings/ratings-00008.zip. Repeat for additional files.",
    )
    args = parser.parse_args()
    if args.audit_cited_profiles and not args.public:
        parser.error("--audit-cited-profiles requires --public")
    if args.age_reference and not args.public:
        parser.error("--age-reference requires --public")
    if args.history_db and not args.public:
        parser.error("--history-db requires --public")
    if args.leaderboard_team and not args.public:
        parser.error("--leaderboard-team requires --public")
    if args.enrollment_snapshot and not args.public:
        parser.error("--enrollment-snapshot requires --public")
    if args.fetch_enrollment and not args.enrollment_snapshot:
        parser.error("--fetch-enrollment requires --enrollment-snapshot")
    if args.save_reader_feedback and not (args.history_db and args.rating_snapshot and args.published_rating_shards):
        parser.error("--save-reader-feedback requires --history-db, --rating-snapshot and --published-rating-shards")
    if args.fetch_archive and not args.rating_snapshot:
        parser.error("--fetch-archive requires --rating-snapshot")
    if args.rating_snapshot and not args.public:
        parser.error("--rating-snapshot requires --public")
    if args.published_rating_shards is not None and (
        not args.rating_snapshot or args.published_rating_shards < 1
    ):
        parser.error(
            "--published-rating-shards requires a snapshot and a positive count"
        )
    if args.rating_snapshot:
        from public_rating_snapshot import ARCHIVE_NAME, scan_snapshot

        if any(not ARCHIVE_NAME.fullmatch(name) for name in args.fetch_archive):
            parser.error(
                "--fetch-archive expects a notes, ratings, or noteStatusHistory shard"
            )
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
        report = public_report(notes)
        if args.leaderboard_team:
            import requests

            import contest_leaderboard

            try:
                report["organizer_leaderboard"] = contest_leaderboard.fetch(args.leaderboard_team)
            except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
                report["organizer_leaderboard_error"] = type(exc).__name__
        if args.enrollment_snapshot:
            from public_rating_snapshot import ARCHIVE_ERRORS
            from public_writer_enrollment import reconcile

            board = report.get("organizer_leaderboard", {})
            board_release = board.get("release_date") if board.get("demo") is False else None
            try:
                report["writer_enrollment"] = reconcile(
                    [row["note_id"] for row in report["notes"]], args.archive_root, args.enrollment_snapshot,
                    board_day=date.fromisoformat(board_release) if board_release else None,
                    fetch_missing=args.fetch_enrollment,
                )
            except ARCHIVE_ERRORS as exc:
                report["writer_enrollment_error"] = {
                    "release_date": args.enrollment_snapshot.isoformat(), "error": type(exc).__name__,
                }
        if args.audit_cited_profiles:
            from public_profile_citations import audit_cited_profiles
            report["cited_profile_audit"] = audit_cited_profiles(report["notes"])

        if args.history_db:
            from compete import END, START

            try:
                db = sqlite3.connect(args.history_db.resolve().as_uri() + "?mode=ro", uri=True)
                try:
                    report["writer_status_history"] = public_status_history(db, include_notes=True)
                    log = args.history_db.with_suffix(".jsonl")
                    required = {"public_feed_impressions", "public_overage_observations"}
                    present = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    if {"public_quota_candidates", "public_rating_receipts", "submissions"} <= present:
                        from public_quota import feedback as quota_feedback
                        from rsi_feedback import latest_reader_feedback

                        report["public_quota_feedback"] = quota_feedback(
                            db, START, END, datetime.now(UTC).timestamp(),
                            first_day_raters=latest_reader_feedback(args.history_db.parent).get("published_raters_by_24h", {}),
                        )
                    if log.is_file() and required <= present:
                        from public_feed_cadence import report as feed_cadence
                        from retry_yield import read_events

                        report["public_feed_cadence"] = feed_cadence(db, read_events(log), datetime.now(UTC).timestamp())
                    from public_early_replies import tracked_team
                    if (early_replies := tracked_team(db, args.history_db.parent, datetime.now(UTC).timestamp())) is not None:
                        report["public_early_reply_followup"] = early_replies
                    if db.execute("SELECT 1 FROM sqlite_master WHERE name='published_post_impressions'").fetchone():
                        from public_fresh_reach import after_publication

                        report["original_post_reach_after_publication"] = after_publication(
                            db, START, END, datetime.now(UTC).timestamp()
                        )
                    if db.execute("SELECT 1 FROM sqlite_master WHERE name='public_precheck_pilot'").fetchone():
                        import public_precheck_pilot

                        report["public_near_zero_pilot"] = public_precheck_pilot.metrics(db, datetime.now(UTC).timestamp(), START)
                    if db.execute("SELECT 1 FROM sqlite_master WHERE name='public_early_reach'").fetchone():
                        from public_fresh_reach import intake_metrics

                        report["observed_high_before_4h"] = intake_metrics(
                            db, START, END, datetime.now(UTC).timestamp()
                        )["observed_high_before_4h"]
                    if "public_gap_followup" in present:
                        from public_fresh_reach import timed_gap_report, trial_metrics

                        now = datetime.now(UTC).timestamp()
                        report["timed_evidence_gaps"] = timed_gap_report(db, START, END, now, trial_metrics(db, START, END, now))
                    if db.execute("SELECT 1 FROM sqlite_master WHERE name='public_reach_readings'").fetchone():
                        from public_reach_pace import forecasts

                        report["original_post_reach_forecasts"] = forecasts(db, START, END, datetime.now(UTC).timestamp())
                finally:
                    db.close()
            except sqlite3.Error as exc:
                parser.exit(1, f"Could not read the writer's status history: {exc}\n")
        reference = args.age_reference
        if reference is None and args.history_db:
            sibling = args.history_db.with_name("public-rating-landmarks.json")
            if sibling.is_file():
                reference = sibling
        if reference:
            from public_rating_landmarks import add_reference
            try:
                add_reference(report, json.loads(reference.read_text()))
            except (OSError, KeyError, TypeError, ValueError) as exc:
                if args.age_reference:
                    parser.exit(1, f"Could not read the historical rating reference: {exc}\n")
                report["historical_reference_error"] = type(exc).__name__
        if args.rating_snapshot:
            report["public_archive"] = scan_snapshot(
                [n["note_id"] for n in report["notes"]],
                args.archive_root,
                args.rating_snapshot,
                args.published_rating_shards,
                fetch=args.fetch_archive,
                receipt_posts={n["note_id"]: n["post_id"] for n in report["notes"]} if args.save_reader_feedback else None,
            )
            if args.save_reader_feedback:
                from public_rating_snapshot import save_reader_feedback
                saved = save_reader_feedback(args.history_db.parent, report["public_archive"], START, END)
                report["rsi_reader_feedback_file"] = saved.name if saved else None
                if saved and "public_quota_feedback" in report:
                    from contextlib import closing

                    with closing(sqlite3.connect(args.history_db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                        report["public_quota_feedback"] = quota_feedback(
                            db, START, END, datetime.now(UTC).timestamp(),
                            first_day_raters=json.loads(saved.read_text()).get("published_raters_by_24h", {}),
                        )
        print(json.dumps(report, indent=2))
    elif args.json:
        print(json.dumps(notes, indent=2))
    else:
        print_report(notes)
