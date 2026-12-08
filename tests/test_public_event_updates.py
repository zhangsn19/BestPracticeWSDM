from datetime import date
from unittest import TestCase
from unittest.mock import patch

import public_event_updates as study
import public_game_results as games
from source_history import HOUR


class EventUpdateTests(TestCase):
    def setUp(self):
        self.day = date(2026, 12, 6)
        self.at = study.study_bounds(self.day)[0] + 24 * HOUR

    def snowflake(self, at):
        return str((at - 1288834974657) << 22)

    def note(self, code, pid, at, source, writer):
        return {
            "tweetId": pid,
            "noteId": str(code),
            "createdAtMillis": str(at),
            "classification": "MISINFORMED_OR_POTENTIALLY_MISLEADING",
            "noteAuthorParticipantId": writer,
            "summary": "Context. https://x.com/issuer/status/" + source + "/photo/1",
        }

    def test_closest_distinct_writers_with_dates_and_common_availability(self):
        pid = self.snowflake(self.at)
        late = self.snowflake(self.at + HOUR)
        old = self.snowflake(self.at - HOUR)
        a = self.note(1, pid, self.at + 2 * HOUR, late, "a")
        b = self.note(2, pid, self.at + 2 * HOUR - 5, old, "b")
        alternatives = [
            self.note(3, pid, self.at + 2 * HOUR - 1, old, "a"),
            self.note(
                4, pid, self.at + 2 * HOUR - 2, self.snowflake(self.at + 3 * HOUR), "c"
            ),
            self.note(5, pid, self.at + 8 * HOUR, old, "d"),
            self.note(6, pid, self.at + 2 * HOUR - 1, pid, "e"),
        ]
        result = study.freeze([a, b, *alternatives], {"a", "b"}, self.day)
        (pair,) = result["pairs"]
        self.assertEqual(
            (pair["later"]["note"], pair["older"]["note"], pair["available_to_both"]),
            ("1", "2", True),
        )
        b["createdAtMillis"] = str(self.at + HOUR - 1)
        self.assertEqual(study.freeze([a, b], set(), self.day)["pairs"], [])
        a["createdAtMillis"] = str(self.at + HOUR + 1)
        self.assertFalse(
            study.freeze([a, b], set(), self.day)["pairs"][0]["available_to_both"]
        )
        self.assertIsNone(
            study.source_id("https://x.com.example/issuer/status/123/photo/1")
        )
        self.assertEqual(
            study.source_id("https://x.com/issuer/status/123/photo/1?s=12"), "123"
        )

    def test_missing_status_contributes_bounds_at_each_landmark(self):
        pairs = [
            {
                "older": {"note": "b", "at": self.at},
                "later": {"note": "a", "at": self.at},
            }
        ]
        status = {
            "createdAtMillis": str(self.at),
            "currentStatus": "CRH",
            "timestampMillisOfCurrentStatus": str(self.at + HOUR),
            "firstNonNMRStatus": "CRH",
            "timestampMillisOfFirstNonNMRStatus": str(self.at + HOUR),
            "timestampMillisOfMostRecentStatusChange": str(self.at + HOUR),
        }
        scores = study.summarize(pairs, {"a": status}, self.at + 100 * HOUR)
        self.assertEqual(
            (scores["72"]["known_pairs"], scores["72"]["net_crh_bounds"]), (0, [0, 1])
        )
        self.assertEqual(scores["168"]["net_crh_bounds"], [-1, 1])

    def test_open_trigger_sees_only_original_and_requires_a_record(self):
        pid = self.snowflake(self.at)
        with patch.object(
            study,
            "get_grok_search_json_response",
            return_value={"decision": "open", "record": ""},
        ) as f:
            self.assertEqual(
                study.predict(pid, {"text": "At halftime."}, "sample")["decision"],
                "error",
            )
            self.assertFalse(f.call_args.kwargs["search"])
        with patch.object(
            study,
            "get_grok_search_json_response",
            return_value={"decision": "check_now", "record": "League gamebook."},
        ):
            self.assertEqual(
                games.fixture(pid, {"text": "We won."}, "sample")["decision"],
                "check_now",
            )
        self.assertEqual(
            games.fixture(pid, None, "sample")["decision"], "missing_input"
        )

    def test_game_sample_is_disjoint_and_cannot_use_url_wording_or_late_notes(self):
        pid = self.snowflake(self.at)
        other = self.snowflake(self.at + 1)
        notes = [
            self.note(11, pid, self.at + HOUR, pid, "a"),
            self.note(12, pid, self.at + HOUR + 1, pid, "b"),
            self.note(13, other, self.at + HOUR, pid, "c"),
        ]
        notes[0]["summary"] = "See here https://example.org/final-score"
        notes[1]["summary"] = "They won 3–1. https://example.org/box"
        notes[2]["summary"] = "The final score was 1-0. https://example.org/box"
        rows = games.select(notes, self.day, 30, {other})["rows"]
        self.assertEqual([(r["post"], r["note"]) for r in rows], [(pid, "12")])
        notes[1]["createdAtMillis"] = str(self.at + 8 * HOUR)
        self.assertEqual(games.select(notes, self.day, 30, {other})["rows"], [])
