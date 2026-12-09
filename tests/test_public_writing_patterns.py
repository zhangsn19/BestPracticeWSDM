from types import SimpleNamespace
from unittest import TestCase

from public_writing_patterns import compare, counts, features, same_post


class WritingPatternTest(TestCase):
    def test_english_writing_cues_exclude_source_urls(self):
        note = SimpleNamespace(post=str((1_780_000_000_000 - 1288834974657) << 22),
                               at=1_780_000_000_001, sources=["https://example.org/parody/2026"], length=20,
                               summary="This remains unconfirmed. https://example.org/parody/2026")
        cues = features(note)
        self.assertEqual((cues["cue_unverified_claim"], cues["cue_manipulated_media"], cues["cue_satire"]),
                         ("present", "absent", "absent"))
        note.summary = "This parody was first archived in 2019."
        self.assertEqual((features(note)["cue_satire"], features(note)["cue_manipulated_media"]), ("present", "present"))

    def test_close_pair_chosen_before_labels_and_crossover_balances_writers(self):
        def row(post, nid, author, mins, sources, y, lang="en"):
            return {
                "post": post,
                "id": nid,
                "note": SimpleNamespace(writer=author, post=post, note=nid),
                "writer": author,
                "at": mins * 60000,
                "sources": set(sources),
                "lang": lang,
                "urls": "one" if len(sources) == 1 else "multiple",
                "y": y,
                "tags": [],
                "characters": 120,
                "year": "absent",
            }

        rows = [
            row("p", "1", "a", 0, ["x"], True),
            row("p", "2", "b", 10, ["x", "y"], False),
            row("p", "3", "c", 1, ["x", "z"], None),
            row("p", "4", "d", 0, ["x", "w"], True, "es"),
            row("q", "5", "a", 22, ["x", "z"], False),
            row("q", "6", "c", 0, ["x"], True),
            row("s", "7", "d", 80, ["x", "u"], True),
            row("s", "8", "e", 0, ["x"], True),
        ]
        for item in rows:
            item["tags"] = ["satire"]
            item["cue_satire"] = "present" if item["id"] in {"2", "3", "4", "5", "7"} else "absent"
        pairs = same_post(rows)
        result = pairs["multiple_urls_shared_source"]
        self.assertEqual(pairs["cue_satire_shared_source"]["overall"], result["overall"])
        for key in ("overall", "writer_balanced"):
            self.assertEqual(result[key]["pairs"], 2)
            self.assertEqual(result[key]["both_known"], 1)
            self.assertEqual(result[key]["only_alternative_crh"], 1)
            self.assertEqual(result[key]["missing_one_or_both"], 1)

    def test_within_strata_compare_does_not_fill_missing_labels(self):
        rows = [
            {"writer": a, "week": 0, "lang": "en", "age": "0-1h", "year": v, "y": y}
            for a, v, y in [
                ("a", "present", True),
                ("a", "absent", False),
                ("a", "present", None),
                ("b", "absent", True),
            ]
        ]
        result = compare(rows, "year", "present", "absent")
        self.assertEqual(result["overlap_weight_per_side"], 1)
        self.assertEqual(
            result["standardized_known_rates"], {"present": 1.0, "absent": 0.0}
        )
        self.assertEqual(counts(rows)["all_note_bounds"], [0.5, 0.75])
