from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from public_length_pairs import Observation
from public_profile_citations import audit_cited_profiles, citation_kind, compare
from source_history import HOUR

PROFILE = "https://x.com/Example"
STATUS = "https://twitter.com/Example/status/10"
OTHER = "https://x.com/bob/status/11"


class ProfileCitationTests(TestCase):
    def test_matches_explicit_profile_to_returned_author_not_url_handle(self):
        notes = [
            {
                "note_id": "1",
                "post_id": "9",
                "cited_urls": [PROFILE, STATUS, "https://x.com/bob"],
            },
            {"note_id": "2", "post_id": "10", "cited_urls": [PROFILE, STATUS]},
            {"note_id": "3", "post_id": "9", "cited_urls": [OTHER]},
        ]
        with patch("note_writer.source_records.run_xurl") as api:
            api.return_value = {
                "data": [{"id": "10", "author_id": "77", "text": "Example text."}],
                "includes": {
                    "users": [
                        {"id": "77", "username": "Bob", "description": "Current bio"}
                    ]
                },
            }
            audit = audit_cited_profiles(notes)
            self.assertIn("username%2Cdescription", api.call_args.args[0][1])
            self.assertEqual(api.call_count, 1)
        rows = {(r["note_id"], r["profile_handle"]): r for r in audit["profiles"]}
        self.assertEqual(rows["1", "example"]["status"], "no_returned_author_match")
        self.assertEqual(rows["1", "bob"]["current_description"], "Current bio")
        self.assertEqual(rows["2", "example"]["status"], "no_external_status_citation")
        with patch(
            "public_profile_citations.x_texts", side_effect=RuntimeError("unavailable")
        ):
            self.assertEqual(
                audit_cited_profiles(notes)["profiles"][0]["status"], "lookup_failed"
            )
        for url in (
            "https://x.com/home",
            "https://notx.com/bob",
            "https://x.com@evil.example/bob",
            "https://x.com/i",
            "https://x.com/search?q=bob",
            "https://x.com/bob/media",
        ):
            self.assertEqual(citation_kind(url, "9"), ("other", None))

    def test_selects_closest_different_writer_before_reading_outcomes(self):
        a = Observation("1", "9", "alice", HOUR, 20, (PROFILE, STATUS), None, "")
        b = replace(a, note="2", at=HOUR - 100, writer="bob", sources=(STATUS,))
        c = replace(b, note="3", at=HOUR - 50)
        same = replace(b, note="4", at=HOUR - 1, writer="alice")
        single = replace(a, note="5", post="20", sources=(PROFILE,))
        item = replace(b, note="6", post="20")
        unrelated = replace(b, note="7", at=HOUR + 1, sources=(OTHER,))
        stats = compare(
            [a, b, c, same, single, item, unrelated],
            {"1": True, "2": True, "5": False, "6": True, "7": False},
        )
        tests = stats["paired"]
        self.assertEqual(tests["any_external_post"]["all"]["profile_only_win"], 1)
        self.assertEqual(
            tests["same_permalink_plus_its_profile"]["all"]["selected_posts"], 1
        )
        self.assertEqual(tests["same_permalink_plus_its_profile"]["all"]["unknown"], 1)
        self.assertEqual(
            tests["profile_vs_same_handle_post"]["all"]["no_profile_only_win"], 1
        )
        self.assertEqual(
            stats["x_link_groups"]["external_post_without_profile"]["history_unknown"],
            2,
        )
