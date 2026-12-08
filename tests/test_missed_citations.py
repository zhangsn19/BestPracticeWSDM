from unittest import TestCase
from unittest.mock import patch

import replay_missed_citations as audit


class MissedCitationTests(TestCase):
    def test_source_identity_and_passage_scope(self):
        url = "https://agency.example/report"
        external = "https://x.com/author/status/234"
        alias = "https://x.com/other/status/234"
        target = "https://x.com/author/status/123"
        unavailable = "https://agency.example/gone"
        mat = audit.material(
            "123",
            "The survey was in July.",
            [external, alias, target, url, unavailable],
            {"234": {"author": "author", "text": "The survey was in July."}},
            {
                url: ("available", ["The survey was in July."]),
                unavailable: ("http_404", []),
            },
        )
        self.assertEqual([r["url"] for r in mat["records"]], [external, url])
        self.assertEqual(mat["states"][target], "target_post")
        self.assertEqual(mat["states"][alias], "author_mismatch")

    def test_literal_copies_words_from_the_frozen_record(self):
        words = "Several dated reports mention the original city survey explicitly."
        source = {"url": "https://example.org/survey", "passages": [words]}
        other = {"url": "https://example.net/other", "text": "Another topic entirely."}
        rows = {
            "one": {
                "intact": {"records": [source]},
                "substituted": {"records": [source, other]},
            },
            "missing": {"intact": {"records": []}},
        }
        controls = audit.literal_cases(rows)
        self.assertEqual(set(controls), {"one"})
        self.assertIn(" ".join(words.split()[:8]), controls["one"]["prose"])
        self.assertEqual(controls["one"]["substituted"]["links"], [other["url"]])
        rows["one"]["substituted"]["records"] = [dict(other, text=words)]
        self.assertNotIn("substituted", audit.literal_cases(rows)["one"])

    def test_fixed_prose_repeat_and_unrelated_citations(self):
        def source(url):
            return {"links": [url], "records": [{"url": url, "passages": ["text"]}]}

        case = {
            "prose": "Archive claim",
            "intact": source("https://example.org/report"),
            "substituted": source("https://example.org/mismatch"),
        }
        calls = []

        def verify(prose, urls, model, source_records):
            calls.append((tuple(urls), bool(source_records)))
            self.assertEqual(prose, case["prose"])
            self.assertTrue(all(r["url"] in urls for r in source_records))
            supported = bool(source_records and urls == case["intact"]["links"])
            return {
                "verdict": "supported" if supported else "unsupported",
                "all_opened": False,
            }

        with patch.object(audit, "verify", side_effect=verify):
            result = audit.check("123", case, "mock")
        self.assertEqual(len(calls), 5)
        self.assertEqual(calls.count((tuple(case["intact"]["links"]), False)), 2)
        stats = audit.summary([result])
        self.assertEqual(stats["intact_three_way"]["only_records_accepted"], 1)
        self.assertEqual(stats["substituted"]["newly_accepted"], 0)
        self.assertEqual(stats["intact"]["by_source_coverage"]["full"]["paired"], 1)
        case["intact"]["records"] = []
        del case["substituted"]
        with patch.object(audit, "verify", side_effect=ValueError) as verify_mock:
            result = audit.check("123", case, "mock")
        verify_mock.assert_called_once()
        stats = audit.summary([result])
        self.assertEqual(stats["intact"]["selected_notes"], 1)
        self.assertEqual(stats["intact"]["completed_checks"], 0)
        self.assertEqual(stats["intact_three_way"]["paired"], 0)
