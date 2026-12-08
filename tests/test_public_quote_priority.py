import sqlite3
from unittest import TestCase
from unittest.mock import patch

import public_quote_additions as additions
import public_quote_priority as ranking
from train_public_post_priority import original_inputs


class QuotePriorityTests(TestCase):
    def test_quote_requires_exact_older_unedited_visible_reference_and_uses_full_text(
        self,
    ):
        result = {
            "data": [
                {
                    "id": "20",
                    "edit_history_tweet_ids": ["20"],
                    "text": "mine",
                    "referenced_tweets": [
                        {"id": "15", "type": "quoted"},
                        {"id": "14", "type": "replied_to"},
                    ],
                }
            ],
            "includes": {
                "tweets": [
                    {"id": "14", "text": "reply"},
                    {
                        "id": "15",
                        "edit_history_tweet_ids": ["15"],
                        "text": "short",
                        "note_tweet": {"text": "complete quote"},
                    },
                ]
            },
        }
        with patch("train_public_post_priority.run_xurl", return_value=result):
            self.assertNotIn("quoted_post_text", original_inputs(["20"])["20"])
            self.assertEqual(
                original_inputs(["20"], include_quote_text=True)["20"][
                    "quoted_post_text"
                ],
                "complete quote",
            )
            result["includes"]["tweets"][1]["edit_history_tweet_ids"] = ["12", "15"]
            self.assertNotIn(
                "quoted_post_text",
                original_inputs(["20"], include_quote_text=True)["20"],
            )

    def test_grading_does_not_show_the_quote_in_a_control_or_repeat(self):
        inputs = {
            "1": {"text": "first", "quoted_post_text": "hidden"},
            "2": {"text": "second"},
        }
        conn = sqlite3.connect(":memory:")
        self.addCleanup(conn.close)

        def levels(batch, model):
            self.assertEqual(len(batch), len({p["text"] for p in batch}))
            return [2 if "quoted_post_text" in p else 1 for p in batch]

        with patch.object(ranking, "triage", side_effect=levels) as judge:
            scores = ranking.score(inputs, "m", conn)
            self.assertEqual(judge.call_count, 3)
            self.assertEqual(scores["with_quote"], {"1": 2, "2": 1})
            self.assertEqual(scores["repeat"], {"1": 1, "2": 1})
            judge.reset_mock()
            self.assertEqual(ranking.score(inputs, "m", conn), scores)
            judge.assert_not_called()

    def test_identical_picks_with_missing_labels_cannot_change_gain_bounds(self):
        rows = [
            {"post": str(i), "label": v, "original": {"quoted_post_text": "q"}}
            for i, v in enumerate([None, True, None, None, True])
        ]
        grades = {
            k: {str(i): 1 for i in range(5)}
            for k in ("original", "repeat", "with_quote")
        }
        grades["with_quote"]["1"] = 2
        stats = ranking.compare(rows, grades)
        self.assertEqual(stats["coverage"]["unpaired"], 1)
        delta = stats["paired_differences"]["quote_vs_original"]
        self.assertEqual(
            (delta["changed"], delta["net_lower"], delta["net_upper"]), (1, 0, 1)
        )
        self.assertEqual(stats["all_selected_outcomes_known"].get("pairs", 0), 0)
        pairs = [({"noteId": "1"}, {"noteId": "2"}), ({"noteId": "3"}, {"noteId": "4"})]
        study = additions.compare(
            pairs,
            {
                "1": "already_visible",
                "2": "material_addition",
                "3": "unclear",
                "4": "material_addition",
            },
            {"2": True},
        )
        self.assertEqual(study["coverage"]["one_adds_other_repeats_or_misses"], 1)
        self.assertEqual(
            study["discordant_contribution_by_author_order"]["addition_written_second"][
                "net_upper"
            ],
            1,
        )
