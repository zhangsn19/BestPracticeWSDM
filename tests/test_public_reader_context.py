import sqlite3
from unittest import TestCase
from unittest.mock import patch

import public_reader_context as study


class ReaderContextTests(TestCase):
    def test_context_uses_only_unedited_earlier_parents_and_labeled_x_attachments(self):
        def post(pid, text):
            return {"id": pid, "text": text, "edit_history_tweet_ids": [pid]}

        p = post("10", "original")
        p["referenced_tweets"] = [
            {"type": "quoted", "id": "5"},
            {"type": "replied_to", "id": "12"},
        ]
        quoted = post("5", "quotation")
        quoted["attachments"] = {"media_keys": ["m", "foreign"]}
        edited = post("8", "edited") | {"edit_history_tweet_ids": ["7", "8"]}
        page = {
            "data": [p, edited],
            "includes": {
                "tweets": [quoted, post("12", "later reference")],
                "media": [
                    {
                        "media_key": "m",
                        "type": "photo",
                        "url": "https://pbs.twimg.com/media/image.jpg",
                    },
                    {
                        "media_key": "foreign",
                        "type": "photo",
                        "url": "https://elsewhere.test/image.jpg",
                    },
                ],
            },
        }
        inputs = study.views({"ids": ["8", "10"], "pages": [page]}, {"8", "10"})
        self.assertEqual(set(inputs), {"10"})
        body, images = inputs["10"]
        self.assertEqual(body, {"author_text": "original", "quoted": "quotation"})
        self.assertEqual(len(images), 1)
        self.assertIn("quoted", images[0][0])
        with (
            sqlite3.connect(":memory:") as db,
            patch.object(study, "judge", return_value="parent_text") as judge,
        ):
            first = study.grade(inputs, "model", db)
            self.assertEqual(judge.call_count, 2)
            self.assertEqual(study.grade(inputs, "model", db), first)
            self.assertEqual(judge.call_count, 2)

    def test_veto_uses_same_post_when_uncertain_and_retains_unknown_outcomes(self):
        scores = {
            "event": {"external_crh_score": 0.1},
            "no_claim": {"external_crh_score": 0.3},
        }
        rows = [
            {
                "post": str(i),
                "tag": ("event" if i % 2 == 0 else "no_claim"),
                "at": 0,
                "crh": label,
            }
            for i, label in enumerate(
                (True, None, False, True, True, False, None, None)
            )
        ]
        pairs = study.switches({"middle": 10, "rows": rows}, scores)
        verdicts = {
            ("1", "context"): "no_assertion",
            ("3", "context"): "original_attachment",
            ("5", "context"): "no_assertion",
        }
        group = study.analyze(pairs, verdicts)["earlier"]
        c = group["veto_vs_reader"]["context"]
        self.assertEqual((c["slots"], c["known"], c["returned_to_fifo"]), (4, 2, 2))
        self.assertEqual((c["net_lower"], c["net_upper"]), (1, 2))
        self.assertEqual(group["reader_vs_fifo_by_context"]["missing"]["slots"], 1)
        with self.assertRaises(ValueError):
            study.switches({"middle": 10, "rows": rows + [rows[0]]}, scores)
