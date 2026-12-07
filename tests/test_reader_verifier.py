from unittest import TestCase
from unittest.mock import patch

from public_length_pairs import Observation
from validate_reader_verifier import ARMS, check, select, summarize

A = "https://x.com/source/status/71"
B = "https://twitter.com/renamed/status/71"


def note(nid, at, helpful, links, *, pid="1"):
    return Observation(
        str(nid),
        pid,
        str(nid),
        at,
        24,
        tuple(links),
        helpful,
        f"Note {nid}. " + " ".join(links),
    )


class ReaderVerifierTests(TestCase):
    def test_choose_closest_before_ratings_and_sample_both_orders(self):
        first = note(11, 1, True, [A])
        second = note(12, 10, False, [B])
        later_winner = [
            note(21, 1, False, [A], pid="2"),
            note(22, 9, True, [B], pid="2"),
        ]
        pairs, counts = select([first, second, *later_winner], 1, set())
        self.assertEqual(
            counts["discordant_before_sampling"], {"earlier": 1, "later": 1}
        )
        self.assertEqual([a.post for a, _ in pairs], ["1", "2"])
        third = note(13, 11, None, [A])
        pairs, counts = select([first, second, third, *later_winner], 1, {"2"})
        self.assertFalse(pairs)
        self.assertEqual(counts["pairs_missing_status"], 1)

    def test_excludes_self_and_sources_beyond_production_limit(self):
        links = [f"https://x.com/source/status/{i}" for i in (1, 4, 5, 6, 71)]
        a = note(11, 1, True, links)
        b = note(12, 10, False, [links[0], B])
        self.assertEqual(select([a, b], 1, set())[1]["matched_posts"], 0)

    @patch("validate_reader_verifier._verify_note")
    @patch("validate_reader_verifier.verification_excerpts")
    @patch("validate_reader_verifier.fetch_excerpt")
    def test_checks_each_draft_in_isolation_and_repeats_identical_control(
        self, target, source, verify
    ):
        a = note(11, 1, False, [A])
        b = note(12, 10, True, [B])
        target.return_value = {"excerpt": "Original post."}
        source.side_effect = lambda pid, urls: [
            {"source_post": urls[0], "excerpt": "Source text"}
        ]
        verify.side_effect = lambda description, text, excerpts: (
            text == b.summary and bool(excerpts)
        )
        row = check((a, b))
        for n in (a, b):
            calls = [c for c in verify.call_args_list if c.args[1] == n.summary]
            self.assertEqual(len(calls), 3)
            self.assertEqual(len({c.args[0] for c in calls}), 1)
            self.assertEqual(sum(c.kwargs["excerpts"] == () for c in calls), 2)
            self.assertNotIn("Note 11.", calls[0].args[0])
            self.assertNotIn("Note 12.", calls[0].args[0])
        report = summarize([row])
        self.assertEqual(report["complete_six_check_pairs"], 1)
        self.assertEqual(report["acceptance"]["cited_excerpts"]["accepted_crh_only"], 1)
        self.assertEqual(
            report["changes_vs_standard"]["repeat_standard"]["first_crh"][
                "newly_accepted"
            ],
            0,
        )
        self.assertEqual(
            report["changes_vs_standard"]["cited_excerpts"]["first_crh"][
                "newly_accepted"
            ],
            1,
        )
        source.side_effect = lambda pid, urls: []
        self.assertEqual(check((a, b))["shared_returned"], 0)
        self.assertEqual(verify.call_count, 6)

    def test_incomplete_pairs_do_not_turn_model_errors_into_rejections(self):
        row = {
            "context": "available",
            "shared_returned": 1,
            "verdicts": {
                "first_crh": dict.fromkeys(ARMS, True),
                "other": dict.fromkeys(ARMS, False),
            },
        }
        row["verdicts"]["first_crh"]["repeat_standard"] = "Timeout"
        report = summarize([row, {"context": "unavailable"}])
        self.assertEqual(report["selected"], 2)
        self.assertEqual(report["incomplete_verifier_pairs"], 1)
        self.assertEqual(report["complete_six_check_pairs"], 0)
        self.assertEqual(sum(report["acceptance"]["standard"].values()), 0)
