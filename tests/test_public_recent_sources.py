import json
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from public_event_updates import study_bounds
from public_recent_sources import (
    MAX_POSTS,
    WINDOW,
    choices,
    freeze,
    previous_posts,
    retrieval,
)


class RecentSourcesTests(TestCase):
    def test_distinct_posts_in_half_open_windows_with_cap(self):
        notes = [{"at": i, "post": str(i)} for i in range(35)]
        notes += [{"at": 35, "post": "34"}, {"at": 36, "post": "target"}]
        times = [n["at"] for n in notes]
        recent = previous_posts(notes, times, 15, 37, "target")
        older = previous_posts(notes, times, 0, 15, "target")
        self.assertEqual(
            [n["at"] for n in recent], [35, *range(33, 33 - MAX_POSTS + 1, -1)]
        )
        self.assertEqual([n["at"] for n in older], list(range(14, -1, -1)))

    def test_only_anchor_history_before_target_creation_enters_equal_pools(self):
        day = date(2026, 12, 6)
        birth = study_bounds(day)[0]

        def row(note, writer, created, at, suffix):
            return {
                "tweetId": str((created - 1288834974657) << 22),
                "noteId": note,
                "noteAuthorParticipantId": writer,
                "createdAtMillis": str(at),
                "classification": "MISINFORMED_OR_POTENTIALLY_MISLEADING",
                "summary": "Record https://example.org/" + suffix,
            }

        targets = [
            row("a", "A", birth, birth + 5, "A"),
            row("b", "B", birth, birth + 10, "B"),
        ]
        # Give both possible anchors a separate, uniquely identifiable history.
        donors = []
        for i, writer in enumerate(["A", "B"]):
            for idx, offset in enumerate([-WINDOW - 1, -WINDOW, -1, 0]):
                at = birth + offset
                donors.append(
                    row(f"{writer}{idx}", writer, at - 500 - i, at, f"{writer}{idx}")
                )
        cohorts = freeze(targets + donors, {"A", "B"}, day)
        (case,) = cohorts["cases"]
        self.assertNotEqual(case["anchor"]["writer"], case["peer"]["writer"])
        self.assertEqual(
            (case["recent_available"], case["older_available"], case["matched_budget"]),
            (2, 1, 1),
        )
        (sample,) = cohorts["sample"]
        self.assertEqual(
            [d["urls"] for d in sample["donors"]],
            [("https://example.org/" + case["anchor"]["writer"] + "2",)],
        )
        conflict = {**targets[0], "summary": "Changed text https://example.org/A"}
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            freeze(targets + [conflict], {"A", "B"}, day)

    def test_blind_input_and_distinct_failure_denominators(self):
        donors = [
            {"urls": ["old", "other"], "text": "past passage", "peer_result": "hidden"}
        ]
        with patch(
            "public_recent_sources.screen_batch",
            side_effect=[ValueError("unavailable"), ["0"]],
        ) as screen:
            tagged = choices({"text": "current", "peer_url": "hidden"}, donors, "model")
            self.assertEqual(
                choices(None, donors, "model"), {"status": "missing_original"}
            )
        for call in screen.call_args_list:
            self.assertEqual(
                call.args[0],
                [
                    {
                        "original": {"text": "current"},
                        "records": [
                            {"urls": ["old", "other"], "passages": ["past passage"]}
                        ],
                    }
                ],
            )
        self.assertEqual(
            tagged,
            {
                "status": "assessed",
                "latest": 0,
                "same_correction": "error",
                "same_record": 0,
            },
        )
        with TemporaryDirectory() as tmp:
            plan, tags = (Path(tmp) / x for x in ("plan", "tags"))
            plan.write_text(
                json.dumps(
                    {
                        "snapshot": "day",
                        "population": {"one": 2},
                        "cases": [
                            {"post": pid, "peer": {"urls": ["other"]}}
                            for pid in ("1", "2")
                        ],
                        "sample": [
                            {"post": pid, "group": "one", "donors": donors}
                            for pid in ("1", "2")
                        ],
                    }
                )
            )
            coded = {
                "model": "model",
                "plan_digest": sha256(plan.read_bytes()).hexdigest(),
                "choices": {"1": tagged, "2": {"status": "missing_original"}},
            }
            tags.write_text(json.dumps(coded))
            g = retrieval(plan, tags)["groups"]["one"]
            self.assertEqual(
                (
                    g["sample"],
                    g["available_originals"],
                    g["missing_original"],
                    g["same_record_peer_match"],
                    g["same_correction_error"],
                    g["comparable"],
                ),
                (2, 1, 1, 1, 1, 0),
            )
            tagged["same_record"] = -1
            tags.write_text(json.dumps(coded))
            with self.assertRaisesRegex(ValueError, "outside"):
                retrieval(plan, tags)
