import itertools
from datetime import date
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import quota_rank as rank
from check_frozen_reviews import compare, replay


def claim(strength, url=""):
    return dict(claim="A date changed", issue=strength, evidence=strength, clarity=strength,
                difference="One week later", record_url=url)


class StabilityTests(TestCase):
    def test_weak_link_cannot_dominate_clear_discrepancy(self):
        for value in (.1, .4, .8, 1):
            linked = claim(value, "https://agency.example/calendar")
            strong = claim(1.8)
            for order in itertools.permutations([strong, linked, claim(8)]):
                self.assertEqual(rank.strongest_claim(list(order)), rank.probe_signals(strong))
            self.assertTrue(rank.strongest_claim([linked, claim(value)])["direct"])

    def test_no_bonus_for_unusable_urls(self):
        for url in ("http://example.org", "https://user@example.org", "https://host:bad/",
                    "https://example.org/a b", "https://[broken", None):
            signal = rank.probe_signals(claim(2, url))
            self.assertFalse(signal["direct"])
            self.assertNotIn("record_url", signal)
            self.assertEqual(signal["issue"], 1)

    def test_bad_item_does_not_erase_batch_or_become_a_negative(self):
        items = [SimpleNamespace(post=SimpleNamespace(post_id=str(i), text="original", created_at=date(2026, 1, 1)),
                                 quoted_post=None, in_reply_to_post=None, suggested_source_links_with_counts=[])
                 for i in range(4)]
        result = {"0": [claim(9)], "1": [None, claim(1)], "2": []}
        with patch.object(rank, "reader_suggestions", return_value=[]), patch.object(
                rank, "attached_images", return_value=[]), patch.object(
                rank, "get_grok_search_json_response", return_value=result):
            ratings = rank.probe(items, None)
        self.assertEqual(set(ratings), {"1", "2"})
        self.assertEqual(ratings["1"], rank.probe_signals(claim(1)))
        self.assertEqual(ratings["2"]["issue"], 0)

    def test_frozen_check_rejects_different_inputs_and_outputs(self):
        original = dict(digest="v1", status="passed", points=80)
        for reason, delta in (("inputs", {"digest": "v2"}), ("score", {"points": 81}),
                              ("decision", {"status": "withheld"})):
            self.assertEqual(compare({"a": original}, {"a": dict(original, **delta)}), {"a": reason})
        self.assertEqual(compare({"a": original}, {}), {"a": "inputs"})
        self.assertFalse(compare({"a": original}, {"a": original}))
        for status in ("unverified", "original_unavailable"):
            self.assertEqual(replay({"status": status}, {}), {"status": status})
