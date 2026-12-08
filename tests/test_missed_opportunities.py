from unittest import TestCase
from unittest.mock import patch

import replay_missed_opportunities as study
from source_history import HOUR


class MissedOpportunitiesTest(TestCase):
    def test_identity_deadlines_and_receipts(self):
        pid = str((1_800_000_000_000 - 1288834974657) << 22)
        other = str(int(pid) + 1)
        at = 1_800_000_000_000 + HOUR

        def note(post, ident, created):
            return {
                "tweetId": post,
                "noteId": ident,
                "createdAtMillis": str(created),
                "classification": "MISINFORMED_OR_POTENTIALLY_MISLEADING",
                "summary": "Context. https://example.org/source",
            }

        def status(nid, created):
            return {
                "noteId": nid,
                "createdAtMillis": str(created),
                "currentStatus": "NMR",
                "firstNonNMRStatus": "CRH",
                "timestampMillisOfFirstNonNMRStatus": str(created + 72 * HOUR),
            }

        notes = [
            note(pid, "1", at),
            note(pid, "2", at + 10),
            note(pid, "3", at),
            note(pid, "4", at),
            note(other, "5", at),
            note(pid, "6", at + 7 * HOUR),
        ]
        histories = [
            status("1", at),
            status("2", at + 10),
            status("3", at + 1),
            status("4", at),
            status("5", at),
            status("6", at + 7 * HOUR),
        ]
        c, g, refs = study.select(
            {pid: 1, other: 2},
            {other: "sending"},
            {"4"},
            notes,
            histories,
            {pid: at + 9 * HOUR},
        )
        self.assertEqual((c["without_team_submission"], c["team_sending"]), (1, 1))
        self.assertEqual([r["note"] for r in refs], ["1"])
        self.assertEqual(g["drafted"]["first_attempt_within_8h"], 0)
        self.assertEqual(g["drafted"]["other_note_already_written"], 1)
        self.assertFalse(
            study.select({pid: 0}, {}, set(), [notes[2], notes[-1]], histories, {})[2]
        )

    def test_blinding_and_same_record_reuse(self):
        url = "https://news.example/primary"
        row = {
            "post": "1234567890",
            "prose": "Hidden historical correction",
            "links": [url],
            "original": {"text": "Original claim " + url, "quoted_post_text": "Quote"},
        }

        def search(desc, recipe, model, query_counts):
            self.assertNotIn(url, desc)
            self.assertNotIn(row["prose"], desc)
            query_counts.update(planned=1, completed=1)
            return [{"url": url}]

        with (
            patch.object(study, "find_research_leads", side_effect=search),
            patch.object(
                study,
                "verify",
                return_value={"verdict": "supported", "all_opened": True},
            ) as verify,
        ):
            pair = study.compare(row, "mock")
        verify.assert_called_once_with(row["prose"], [url], "mock")
        stats = study.summarize(
            [
                pair,
                {"input_unavailable": True},
                {"arms": {k: {"error": "offline"} for k in study.RECIPES}},
            ]
        )
        self.assertEqual(
            (stats["selected"], stats["complete_pairs"], stats["unavailable_original"]),
            (3, 1, 1),
        )
        self.assertEqual(stats["paired_support"], {"both": 1})
        for arm in stats["arms"].values():
            self.assertEqual(
                (arm["supported_all_opened"], arm["exact_citation"]), (1, 1)
            )
