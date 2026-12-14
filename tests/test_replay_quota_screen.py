import json
from unittest import TestCase

from replay_quota_screen import ARM, replay, timestamp


def cycle(post="post", digest="secret-digest", score=-0.3, relation="direct_evidence"):
    def row(event, **fields):
        return dict(event=event, post_id=post, at="2026-12-12T16:00:00Z", **fields)

    return [
        row("draft_attempt", stage=ARM, mode="public", draft_hash=digest, score=score,
            outcome="nonpositive"),
        row("public_quota_material_review", draft_hash=digest, evidence="gateway_pages",
            supported=True, all_citations_checked=True, relation=relation),
        row("public_quota_research_result", outcome="nonpositive"),
        row("public_quota_decision", score=score, outcome="nonpositive", verified=None),
    ]


def run_log(rows, **options):
    return replay(map(json.dumps, rows), **options)


class QuotaScreenReplayTests(TestCase):
    def test_parallel_posts_deduplication_band_and_aggregates_only(self):
        left, right = cycle(), cycle("other", score=-0.5, relation="complete_record")
        rows = [r for pair in zip(left, right) for r in pair]
        rows += cycle() + cycle(digest="other", score=0)
        rows += cycle("context", relation="documented_limitation") + cycle("lower", score=-0.51)
        report = run_log(rows)
        self.assertEqual(report["material_verified_nonpositive_blocked"], {"drafts": 5, "posts": 4})
        self.assertEqual(report["potential_extra_checks"], {"drafts": 3, "posts": 2})
        self.assertEqual(run_log(rows, floor=0)["potential_extra_checks"]["drafts"], 1)
        self.assertIsNone(report["nonpositive_rewrites"]["positive_rate"])
        self.assertNotIn("secret-digest", json.dumps(report))

    def test_require_a_complete_ordered_study_and_exact_material_review(self):
        a, m, r, d = cycle()
        for rows in (
            [a, m, r], [a, m, d], [a, r, m, d], [a, d, m, r, d],
            [a, m, r, {"event": "public_quota_batch"}, d], [a, m, r, a, d],
            [a, dict(m, draft_hash="other"), r, d], [a, dict(m, all_citations_checked=False), r, d],
            [a, dict(m, supported=False), r, d], [a, dict(m, evidence=None), r, d],
            [a, m, r, dict(d, verified="gateway_pages")], [a, m, r, dict(d, score=-0.2)],
            [a, m, r, dict(d, outcome="expired")], [a, m, r, dict(d, draft_hash="other")],
            [dict(a, mode="test"), m, r, d], [dict(a, score=False), m, r, dict(d, score=0)],
        ):
            with self.subTest(rows=rows):
                self.assertEqual(run_log(rows)["material_verified_nonpositive_blocked"]["drafts"], 0)

    def test_second_draft_uses_exact_score_and_hash(self):
        a, m, r, d = cycle(score=-0.35488182306289673)
        first = dict(a, draft_hash="first", score=-0.3225686252117157)
        second = dict(a, stage=ARM + "_revisit")
        rewrite = dict(r, event="public_quota_second_draft", first="nonpositive")
        rows = [first, second, rewrite, rewrite, m, r, d]
        report = run_log(rows)
        self.assertEqual(report["potential_extra_checks"]["drafts"], 1)
        self.assertEqual(report["nonpositive_rewrites"]["attempts"], 1)
        self.assertEqual(report["nonpositive_rewrites"]["positive_rate"], 0)
        # The old decisions had no hash, so a score tie is ambiguous.
        rows[0] = dict(first, score=second["score"])
        self.assertEqual(run_log(rows)["potential_extra_checks"]["drafts"], 0)
        rows[-1] = dict(d, draft_hash=a["draft_hash"])
        self.assertEqual(run_log(rows)["potential_extra_checks"]["drafts"], 1)
        rows += [first, dict(second, outcome="positive", score=0.2), dict(rewrite, outcome="positive")]
        self.assertEqual(run_log(rows)["nonpositive_rewrites"]["positive_rate"], 0.5)

    def test_time_zone_boundary_and_invalid_input(self):
        rows = cycle()
        since = timestamp("2026-12-13T00:00:00+08:00")
        self.assertEqual(run_log(rows, since=since)["potential_extra_checks"]["drafts"], 1)
        rows[0]["at"] = "2026-12-12T15:59:59Z"
        self.assertEqual(run_log(rows, since=since)["potential_extra_checks"]["drafts"], 0)
        with self.assertRaises(ValueError):
            timestamp("2026-12-13T00:00:00")
        for floor in (float("nan"), float("-inf"), 0.1):
            with self.assertRaises(ValueError):
                run_log(rows, floor=floor)
        with self.assertRaisesRegex(ValueError, "line 1"):
            replay(["{"])
