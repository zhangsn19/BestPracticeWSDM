import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from public_length_pairs import Observation
from public_revision_traits import (
    counts,
    judge,
    matched_pairs,
    nominate,
    run,
    sample_pairs,
)
from replay_feedback_revisions import TRAITS
from replay_public_revisions import frozen_public_trait
from rsi_feedback import operational
from source_history import periods


def pair(post, at=100, helpful=True):
    a = Observation("a" + post, post, "one", at, 20, ("u",), helpful, "One account")
    return a, replace(
        a,
        note="b" + post,
        writer="two",
        at=at + 5,
        summary="Other account",
        helpful=not helpful,
    )


class PublicRevisionTraitTests(TestCase):
    def test_selects_closest_shared_source_without_reading_labels(self):
        a, b = pair("p")
        c = replace(b, note="c", at=a.at + 1, helpful=None)
        self.assertEqual(matched_pairs([a, b, c]), [(a, c)])
        self.assertEqual(sample_pairs([(a, c)], 20)[0], [])
        self.assertFalse(matched_pairs([a, replace(b, sources=("different",))]))
        self.assertFalse(matched_pairs([a, replace(b, writer=a.writer)]))
        self.assertFalse(matched_pairs([a, replace(b, at=a.at)]))
        sample, available = sample_pairs(
            [pair("p"), pair("q"), pair("r", helpful=False)], 1
        )
        self.assertEqual(available, {"earlier": 2, "later": 1})
        self.assertEqual(len(sample), 2)

    def test_judges_both_orders_and_keeps_coverage(self):
        notes = pair("p")

        def compare(excerpt, a, b, *, model):
            self.assertEqual(excerpt, "public excerpt")
            self.assertEqual({a, b}, {"One account", "Other account"})
            winner = "A" if a == notes[0].summary else "B"
            return dict.fromkeys(TRAITS, "tie") | {
                "preserved_scope": winner,
                "named_subject": "A",
            }

        with (
            patch(
                "public_revision_traits.read_post",
                return_value=("available", "public excerpt"),
            ),
            patch("public_revision_traits.compare_traits", side_effect=compare) as mock,
        ):
            row = judge(notes, "fixture")
        self.assertEqual(
            mock.call_args_list[0].args[1:], mock.call_args_list[1].args[:0:-1]
        )
        self.assertEqual(row["results"]["preserved_scope"], "correct")
        self.assertEqual(row["results"]["named_subject"], "order_disagreement")
        rows = [
            row,
            {"context": "unavailable"},
            {"context": "available", "error": "RuntimeError"},
        ]
        tally = counts(rows, "preserved_scope")
        self.assertEqual(
            (tally["selected_posts"], tally["correct"], tally["judge_errors"]),
            (3, 1, 1),
        )
        self.assertIsNone(nominate({"x": tally}))
        win = dict(tally, correct=2)
        self.assertIsNone(nominate({"x": win, "y": win}))
        self.assertEqual(nominate({"x": win, "y": tally}), "x")

    def test_frozen_discovery_precedes_disjoint_later_post_and_only_aggregates_go_to_designer(
        self,
    ):
        snapshot = date(2026, 12, 6)
        start, _, late, _ = periods(snapshot)
        rows = [
            *pair("old", start),
            *pair("old2", start),
            *pair("old", late),
            *pair("new", late, False),
        ]

        def answer(notes, model):
            return {
                "post_id": notes[0].post,
                "context": "available",
                "same_sources": True,
                "earlier_helpful": notes[0].helpful,
                "results": dict.fromkeys(TRAITS, "tie")
                | {"preserved_scope": "correct"},
            }

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "replays/public-revision-traits-test.jsonl"
            args = SimpleNamespace(
                snapshot=snapshot,
                model="fixture",
                log=log,
                notes=[],
                status=[],
                enrollment=[],
                workers=1,
                per_order=2,
                qualification_replays=None,
            )
            with (
                patch("public_revision_traits.read_notes", return_value=(rows, 0, 0)),
                patch("public_revision_traits.judge", side_effect=answer),
            ):
                report = run(args)
            self.assertEqual(report["holdout"]["all"]["selected_posts"], 1)
            self.assertEqual(report["holdout"]["all"]["correct"], 1)
            events = list(map(json.loads, log.read_text().splitlines()))
            self.assertEqual(
                [
                    e["posts"]
                    for e in events
                    if e.get("period") == "holdout" and "posts" in e
                ],
                [["new"]],
            )
            freeze = next(
                i for i, e in enumerate(events) if e["event"] == "public_trait_frozen"
            )
            self.assertLess(
                freeze,
                next(i for i, e in enumerate(events) if e.get("period") == "holdout"),
            )
            feed = operational(root, "public")["human_rated_revision_traits"][0]
            self.assertEqual(feed["frozen_criterion"], "preserved_scope")
            self.assertNotIn("post_id", json.dumps(feed))
            self.assertEqual(frozen_public_trait(log, "fixture"), "preserved_scope")
            with self.assertRaises(ValueError):
                frozen_public_trait(log, "wrong-model")
            events.insert(-1, events.pop(freeze))
            log.write_text("\n".join(json.dumps(e) for e in events))
            with self.assertRaises(ValueError):
                frozen_public_trait(log, "fixture")
