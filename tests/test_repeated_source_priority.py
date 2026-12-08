import sqlite3
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from public_repeated_source_priority import (
    candidates,
    compare,
    repeated_sources,
    screened_sources,
)
from train_public_post_priority import original_inputs


class RepeatedSourceTests(TestCase):
    def test_distinct_donors_and_reference_exclusion(self):
        self.assertEqual(
            repeated_sources(
                [
                    ("a", ["x", "x", "y"], "one"),
                    ("a", ["y"], "duplicate post"),
                    ("b", ["x"], "two"),
                ]
            ),
            {"x": ["one", "two"]},
        )
        index = Mock(as_of=datetime(2026, 11, 2, tzinfo=UTC))
        index.matching_notes.return_value = []
        pid = "2130083974966067690"
        self.assertIsNone(candidates(index, "1", {"text": "old", "reference_ids": []}))
        self.assertIsNone(candidates(index, pid, None))
        api = {
            "data": [
                {
                    "id": pid,
                    "text": "claim",
                    "edit_history_tweet_ids": [pid],
                    "referenced_tweets": [{"id": "nested", "type": "quoted"}],
                }
            ]
        }
        with patch("train_public_post_priority.run_xurl", return_value=api):
            original = original_inputs([pid], include_reference_ids=True)[pid]
            self.assertNotIn("reference_ids", original_inputs([pid])[pid])
        self.assertEqual(candidates(index, pid, original), {})
        index.matching_notes.assert_called_once_with(["claim"], {pid, "nested"})

    def test_unknowns_and_equal_choices_do_not_change_gain(self):
        rows = [
            SimpleNamespace(post=str(i), note=str(i), summary="https://example.net/a")
            for i in range(7)
        ]
        lead = {"https://example.net/a"}
        sources = dict(
            zip(
                [r.post for r in rows],
                [set(), lead, lead, lead, None, lead, lead],
                strict=True,
            )
        )
        labels = {"1": True, "5": True, "6": False}
        result = compare(rows, sources, labels)
        self.assertEqual(result["coverage"]["unpaired"], 1)
        self.assertEqual(result["coverage"]["fallback_missing"], 1)
        self.assertEqual(result["coverage"]["switched"], 1)
        self.assertEqual(
            (result["paired"]["net_lower"], result["paired"]["net_upper"]), (0, 1)
        )
        self.assertEqual(result["by_signal"]["repeated"]["exact_later_citation"], 5)

    def test_failed_screen_is_unknown_and_successful_blind_choice_is_cached(self):
        cache = sqlite3.connect(":memory:")
        self.addCleanup(cache.close)
        matches = {"1": {"u": ["donor1", "donor2"]}, "2": None, "3": {}}
        originals = {"1": {"text": "claim", "target_label": "must stay hidden"}}
        with patch(
            "public_repeated_source_priority.screen_batch", side_effect=ValueError
        ):
            result, counts = screened_sources(matches, originals, "model", cache)
        self.assertEqual(result, {"1": None, "2": None, "3": set()})
        self.assertEqual(counts["unavailable"], 1)
        with patch(
            "public_repeated_source_priority.screen_batch", return_value=["0"]
        ) as judge:
            for _ in range(2):
                result, counts = screened_sources(matches, originals, "model", cache)
            judge.assert_called_once_with(
                [
                    {
                        "original": "claim",
                        "records": [{"url": "u", "passages": ["donor1", "donor2"]}],
                    }
                ],
                "model",
            )
        self.assertEqual(result, {"1": {"u"}, "2": None, "3": set()})
        self.assertEqual(counts["applicable_lead"], 1)
