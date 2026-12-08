import json
import subprocess
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from cnapi.legacy_auth import request
from public_reply_leads import available, lookup, reply_records, screen
from validate_reply_leads import assess_reference, compare_search


class ReplyLeadTests(TestCase):
    def test_direct_unedited_author_and_prior_linked_status_only(self):
        at = 1796700000

        def pid(sec):
            return str(((sec * 1000 - 1288834974657) << 22) + 3)

        target = pid(at - 180)
        rid = pid(at - 30)
        linked = pid(at - 181)
        short = "https://t.co/doc"
        media = "https://t.co/photo"
        quote = "https://t.co/quote"
        future = "https://t.co/future"
        row = {
            "id": rid,
            "edit_history_tweet_ids": [rid],
            "author_id": "123",
            "referenced_tweets": [{"type": "replied_to", "id": target}],
            "text": f"Original record {short} {media} {quote} {future}",
            "entities": {
                "urls": [
                    {"url": short, "expanded_url": "https://example.org/doc"},
                    {
                        "url": media,
                        "expanded_url": "https://x.com/a/status/" + rid,
                        "media_key": "pic",
                    },
                    {"url": quote, "expanded_url": "https://x.com/b/status/" + linked},
                    {
                        "url": future,
                        "expanded_url": "https://x.com/b/status/" + pid(at + 30),
                    },
                    {
                        "url": "https://t.co/hidden",
                        "expanded_url": "https://example.org/hidden",
                    },
                ]
            },
        }
        ans = reply_records([row], target, "123", at, "author")
        self.assertEqual(
            set(ans[rid]["urls"]),
            {
                "https://example.org/doc",
                "https://x.com/i/status/" + linked,
                "https://x.com/i/status/" + rid,
            },
        )
        alternatives = [
            {**row, "withheld": {"country_codes": ["XX"]}},
            {**row, "edit_history_tweet_ids": [rid, "2"]},
            {**row, "referenced_tweets": [{"type": "quoted", "id": target}]},
            {**row, "referenced_tweets": [{"type": "replied_to", "id": pid(at - 200)}]},
            {**row, "id": pid(at), "edit_history_tweet_ids": [pid(at)]},
            {**row, "author_id": "456"},
        ]
        self.assertEqual(reply_records(alternatives, target, "123", at, "author"), {})
        snap = {k: {"status": "ok", "records": ans} for k in ("author", "linked")}
        for v in available(snap):
            self.assertEqual(len(v["passages"]), 1)
        with self.assertRaises(ValueError):
            request(["-X", "POST", "/2/tweets/search/recent?query=test", "-d", "{}"])

    def test_partial_search_not_counted_as_absence(self):
        with patch(
            "public_reply_leads.run_xurl",
            side_effect=subprocess.CalledProcessError(1, ["xurl"]),
        ):
            failed = lookup("1", "2", 1796700000, "author")
        snap = {"author": failed, "linked": {"status": "ok", "records": {}}}
        row = {"original": {"text": "claim"}, "snapshots": {"first": snap}}
        with patch("public_reply_leads.screen_batch") as judge:
            self.assertEqual(
                screen(row, "first", "model"), {"status": "incomplete_lookup"}
            )
            judge.assert_not_called()

    def test_reference_is_hidden_until_after_selection_and_status_links_are_canonicalized(
        self,
    ):
        url = "https://x.com/i/status/999"
        record = {
            "state": "available",
            "snapshots": {
                "before_note": {
                    "author": {
                        "status": "ok",
                        "records": {
                            "1": {"own": True, "text": "Statement", "urls": [url]}
                        },
                    },
                    "linked": {"status": "ok", "records": {}, "more": True},
                }
            },
        }
        row = {
            "post": "3",
            "original": {"text": "Original"},
            "prose": "Withheld correction",
            "links": ["https://twitter.com/user/status/999"],
        }
        with (
            patch("public_reply_leads.screen_batch", return_value=["0"]) as judge,
            patch(
                "validate_reply_leads.verify",
                return_value={"verdict": "supported", "all_opened": True},
            ) as verifier,
        ):
            counts = assess_reference(row, record, "model")
        prompt = judge.call_args.args[0]
        self.assertNotIn("Withheld correction", str(prompt))
        self.assertNotIn(row["links"][0], str(prompt))
        self.assertEqual(
            (
                counts["selected_reference"],
                counts["reference_in_returned_pool"],
                counts["linked_truncated"],
                counts["choice_supported_all_opened"],
            ),
            (1, 1, 1, 1),
        )
        self.assertEqual(verifier.call_count, 2)
        self.assertEqual(
            assess_reference(row, {"state": "outside_recent_search"}, "model"),
            Counter(posts=1, outside_recent_search=1),
        )

    def test_additional_source_counts_require_completed_baseline_for_same_post(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            plan = root / "plan"
            sample = [
                {"post": pid, "links": ["https://example.org/ref"]}
                for pid in ["1", "2"]
            ]
            plan.write_text(json.dumps({"snapshot": "day", "rows": sample}))
            digest = sha256(plan.read_bytes()).hexdigest()
            snapshot = {
                "author": {"status": "ok", "records": {}},
                "linked": {
                    "status": "ok",
                    "records": {
                        "r": {
                            "text": "link",
                            "own": False,
                            "urls": ["https://example.org/ref"],
                        }
                    },
                },
            }
            cache = root / "records"
            cache.write_text(
                json.dumps(
                    {
                        "cohort_digest": digest,
                        "records": {
                            r["post"]: {
                                "state": "available",
                                "snapshots": {"before_note": snapshot},
                            }
                            for r in sample
                        },
                    }
                )
            )
            paths = []
            for pid, split, links in (
                ("1", "discovery", []),
                ("2", "holdout", ["https://example.org/ref#title"]),
            ):
                path = root / split
                rows = [
                    {
                        "event": "missed_source_start",
                        "plan_digest": digest,
                        "split": split,
                    },
                    {
                        "event": "missed_source_pair",
                        "post_id": pid,
                        "result": {
                            "arms": {
                                "primary_record": {"links": links},
                                "publisher_and_account": {
                                    "error": "partial_search",
                                    "links": [],
                                },
                            }
                        },
                    },
                    {"event": "missed_source_result", "split": split},
                ]
                path.write_text("\n".join(map(json.dumps, rows)))
                paths.append(path)
            groups = compare_search(plan, cache, paths)["groups"]
            self.assertEqual(
                groups["discovery"]["primary_record"][
                    "additional_posts_with_a_reference"
                ],
                1,
            )
            self.assertEqual(
                groups["holdout"]["primary_record"][
                    "additional_posts_with_a_reference"
                ],
                0,
            )
            self.assertEqual(
                groups["discovery"]["publisher_and_account"]["comparable"], 0
            )
            with self.assertRaises(ValueError):
                compare_search(plan, cache, paths[:1])
