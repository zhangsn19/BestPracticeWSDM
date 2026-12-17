"""Report front-to-back denominators from this writer's historical and current event formats."""

import argparse
import json
import sqlite3
from contextlib import closing
from collections import Counter
from hashlib import sha256
from pathlib import Path

from quality import rate, rating_label

TIMED_GAP = "growing_2_to_4h_after_early_gap"


def reach(successes, posts):
    good, count = len(successes & posts), len(posts)
    return {
        "successful_posts": good,
        "observed_posts": count,
        "fraction_to_date": good / count if count else None,
    }


def remember_timed_gap_draft(db, post, at, route="usual"):
    """Count a drafted post once per route and only after assignment to the timed trial."""
    db.execute(
        """INSERT OR IGNORE INTO public_timed_gap_drafts(post,route,at)
           SELECT post,?,? FROM public_reach_trials WHERE post=? AND entry=? AND at<=?""",
        (route, at, post, TIMED_GAP, at),
    )


def public_intake(db, start, end, now):
    """Account for previously observed fresh arrivals, grouped by first observation time."""
    rows = db.execute(
        """SELECT i.created,EXISTS(SELECT 1 FROM public_attempts a WHERE a.post=i.post),
                  s.stage,s.rating,s.at
           FROM public_feed_impressions i LEFT JOIN submissions s ON s.mode='public' AND s.post=i.post
           WHERE i.seen_at>=? AND i.seen_at<? AND i.seen_at<=?""",
        (start, end, now),
    ).fetchall()
    attempted = sum(done for _, done, _, _, _ in rows)
    waiting = sum(not done and created + 8*3600 > now for created, done, _, _, _ in rows)
    submitted = [rating for _, _, stage, rating, at in rows if stage == "confirmed" and at is not None and at <= now]
    audit_start = db.execute(
        "SELECT value FROM state WHERE key='public_head_audit_since'"
    ).fetchone()
    old, initial = db.execute(
        """SELECT count(*)-coalesce(sum(on_audit_start),0),coalesce(sum(on_audit_start),0)
           FROM public_overage_observations WHERE seen_at>=? AND seen_at<? AND seen_at<=?""",
        (start, end, now),
    ).fetchone()
    return {
        "head_age_audit_since": float(audit_start[0]) if audit_start else None,
        "overage_on_audit_start_page": initial,
        "first_recorded_overage_after_audit_start": old,
        "fresh_arrivals_seen": len(rows),
        "with_completed_attempt": attempted,
        "under_8h_without_completed_attempt": waiting,
        "aged_out_without_completed_attempt": len(rows) - attempted - waiting,
        "confirmed_submissions": len(submitted),
        "currently_crh": sum(rating_label(v) == "CRH" for v in submitted),
    }


def public_yield(db, start, end):
    """Count distinct completed public posts and contemporaneous official submissions."""
    rows = db.execute(
        """SELECT a.post,a.drafted,s.post,s.rating FROM public_attempts a
           LEFT JOIN submissions s ON s.mode='public' AND s.stage='confirmed' AND s.post=a.post
               AND s.at>=? AND s.at<?
           WHERE a.window_start=?""",
        (start, end, start),
    ).fetchall()
    attempted = {post for post, _, _, _ in rows}
    drafted = {post for post, has_draft, _, _ in rows if has_draft}
    ratings = {
        post: rating_label(rating) or "unknown"
        for _, _, post, rating in rows
        if post is not None
    }
    helpful = {post for post, rating in ratings.items() if rating == "CRH"}
    return {
        "crh_per_attempted_post": reach(helpful, attempted),
        "crh_per_drafted_post": reach(helpful, drafted),
        "crh_per_confirmed_submission": reach(helpful, set(ratings)),
        "latest_rating_counts": dict(Counter(ratings.values())),
    }


def summarize(directory):
    researched, drafted, verified, evaluated, positive, local = (
        set() for _ in range(6)
    )
    fingerprints, repeats = set(), set()
    test_attempts, test_drafted = set(), set()
    test_verified, test_scored, test_positive = set(), set(), set()
    first_attempt_at = None
    counts = Counter()
    citation_checks = {}
    for path in sorted(directory.glob("*.jsonl")):
        model = ""
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                # A concurrent writer can have an incomplete trailing line.
                continue
            kind, post = row.get("event"), row.get("post_id")
            if kind == "started":
                model = row.get("model", "")
            if not post:
                continue
            event_id = (row.get("at"), kind, post)
            if event_id in repeats:
                continue
            repeats.add(event_id)
            if model.startswith("fullfact-local"):
                if kind == "decision":
                    local.add(post)
                continue
            if kind not in {
                "decision",
                "revision",
                "evaluation",
                "evaluation_error",
                "draft_attempt",
            }:
                continue
            researched.add(post)
            if kind == "evaluation":
                counts["x_scores"] += 1
                evaluated.add(post)
                if row["claim_opinion_score"] > 0:
                    counts["positive_x_scores"] += 1
                    positive.add(post)
            if (
                kind in {"evaluation", "evaluation_error"}
                or row.get("outcome") in {"model_pass", "passed"}
                or row.get("verified")
            ):
                verified.add(post)
            digest = row.get("draft_hash")
            if row.get("draft"):
                digest = sha256(row["draft"].encode()).hexdigest()
            if digest:
                fingerprints.add((post, digest))
            if digest or any(
                str(row.get(k, "")).startswith("DRAFT FAILED")
                for k in ("incumbent", "challenger", "outcome")
            ):
                drafted.add(post)
            if kind == "draft_attempt":
                if "cited_urls_with_reported_page_action" in row:
                    actions = citation_checks.setdefault(
                        row.get("mode", "unknown"), Counter()
                    )
                    actions.update(
                        checked_draft_versions=1,
                        cited_urls=row["cited_urls"],
                        matching_urls=row["cited_urls_with_reported_page_action"],
                        supported_with_no_matching_action=int(
                            bool(row.get("verified"))
                            and row["cited_urls_with_reported_page_action"] == 0
                        ),
                    )
                counts["instrumented_model_attempts"] += 1
                if row.get("mode") == "test":
                    test_attempts.add(post)
                    if first_attempt_at is None or row["at"] < first_attempt_at:
                        first_attempt_at = row["at"]
                    if digest:
                        test_drafted.add(post)
                    if row.get("verified"):
                        test_verified.add(post)
                    score = row.get("score")
                    if score is not None:
                        counts["test_score_calls"] += 1
                        test_scored.add(post)
                        if score > 0:
                            test_positive.add(post)
    drafted.update(verified)
    report = {
        "citation_page_actions_by_mode": citation_checks,
        "network_unique_candidate_posts": len(researched),
        "network_posts_with_generated_draft_lower_bound": len(drafted),
        "distinct_generated_texts_with_fingerprint_lower_bound": len(fingerprints),
        "network_posts_with_verified_draft_lower_bound": len(verified),
        "network_posts_with_x_score": len(evaluated),
        "x_score_calls_with_result": counts["x_scores"],
        "positive_x_score_calls": counts["positive_x_scores"],
        "posts_with_any_positive_x_score": len(positive),
        "network_attempt_events_since_instrumentation": counts[
            "instrumented_model_attempts"
        ],
        "local_match_unique_posts": len(local),
        "unique_posts_across_network_and_local": len(local | researched),
    }
    path = directory / "competition.sqlite3"
    if not path.exists():
        return report
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db, db:
        submitted = {
            p
            for (p,) in db.execute(
                "SELECT post FROM submissions WHERE mode='test' AND stage='confirmed'"
            )
        }
        report["test_confirmed_posts"] = len(submitted)
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='official_quality'"
        ).fetchone():
            outcomes = dict(
                db.execute("SELECT post,value FROM official_quality WHERE mode='test'")
            )
            good = {p for p in submitted if outcomes.get(p) == 1}
            report.update(
                test_all_three_evaluated=len(submitted & outcomes.keys()),
                test_triple_high=len(good),
                triple_high_among_network_candidates=len(good & researched),
                triple_high_among_posts_with_known_drafts=len(good & drafted),
            )
            observed_submitted = test_attempts & submitted
            report["instrumented_test"] = {
                "first_logged_attempt_at": first_attempt_at,
                "selection": {
                    "attempted_posts": len(test_attempts),
                    "drafted_posts": len(test_drafted),
                    "passed_evidence_check_posts": len(test_verified),
                    "posts_with_x_precheck_result": len(test_scored),
                    "x_precheck_calls_with_result": counts["test_score_calls"],
                    "posts_with_positive_x_precheck": len(test_positive),
                    "submitted_posts": len(observed_submitted),
                },
                "triple_high_per_attempted_post": reach(good, test_attempts),
                "triple_high_per_drafted_post": reach(good, test_drafted),
                "triple_high_per_resolved_submission": rate(
                    [outcomes.get(post) for post in observed_submitted]
                ),
            }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path(".run"))
    print(json.dumps(summarize(p.parse_args().directory), indent=2))
