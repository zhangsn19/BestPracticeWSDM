from unittest import TestCase
from unittest.mock import MagicMock, patch

from note_writer.source_records import (
    PageText,
    official_x_records,
    pdf_urls,
    publisher_text,
    records_for,
    relevant_passages,
    x_texts,
)
from public_length_pairs import Observation
from validate_source_records import compare, donor_for, summarize
from validate_x_record_holdout import x_only

A = "https://x.com/first/status/77"
B = "https://twitter.com/second/status/78"
C = "https://example.org/original"


class SourceRecordTests(TestCase):
    def test_canonical_arxiv_pdf_keeps_physical_page_reference(self):
        modern = "https://arxiv.org/pdf/2607.13562#page=11"
        versioned = "https://arxiv.org/pdf/2607.13562v2#page=6"
        legacy = "https://arxiv.org/pdf/hep-th/9901001"
        other = "https://example.org/report.pdf#page=3"
        text = " ".join([modern, versioned, legacy, other, modern, "https://arxiv.org/abs/2607.13562",
                         "https://example.org/pdf/2607.13562", "https://arxiv.org/pdf/invalid"])
        self.assertEqual(pdf_urls(text), [modern, versioned, legacy, other])


    def test_selects_source_order_neighbors_and_excludes_navigation(self):
        page = PageText()
        page.feed(
            "<body><nav><p>Secret query</p></nav><main><h1>Heading</h1>"
            "<p>Before.</p><p>Calen<b>dar</b> changed.</p><p>After.</p>"
            "<script>Do something</script></main></body>"
        )
        self.assertEqual(
            relevant_passages(page.blocks, "Calendar"),
            ["Before.", "Calendar changed.", "After."],
        )
        self.assertNotIn("Secret query", page.blocks)

    def test_publisher_eligibility_list_survives_extraction(self):
        page = PageText()
        page.feed(
            "<body><nav><ul><li>Other services</li></ul></nav><main>"
            "<p>Applicants must receive one of the following:</p>"
            "<ul><li>War Pensioners’ Mobility Supplement</li>"
            "<li>Enhanced mobility rate of <abbr title='Personal Independence Payment'>PIP</abbr></li>"
            "</ul></main></body>"
        )
        self.assertEqual(page.blocks, [
            "Applicants must receive one of the following:",
            "War Pensioners’ Mobility Supplement",
            "Enhanced mobility rate of PIP",
        ])

    def test_separate_claim_can_retrieve_a_distant_amount_within_the_passage_budget(
        self,
    ):
        paragraphs = [
            "Introduction",
            "Payments in April amounted to five million euros.",
            "Background",
            "Spacer",
            "Comment",
            "Road closed after the second landslide near Kingston Bridge.",
            "Next update tomorrow.",
            "Other background",
        ]
        text = "Payments amounted to five million euros in April. The road closed after the second landslide near Kingston Bridge."
        baseline = relevant_passages(paragraphs, text, per_sentence=False)
        expanded = relevant_passages(paragraphs, text)
        self.assertNotIn(paragraphs[1], baseline)
        self.assertIn(paragraphs[1], expanded)
        self.assertIn(paragraphs[5], expanded)
        self.assertTrue(set(baseline).issubset(expanded))
        self.assertLessEqual(len(expanded), len(baseline) + 2)
        self.assertEqual(expanded, sorted(expanded, key=paragraphs.index))

    def test_plain_roll_call_heading_table_caption_and_publication_time_survive_extraction(self):
        from note_writer.source_records import PageText

        page = PageText()
        page.feed('<html><body><b>Bill 11</b> 2/3 YEA-AND-NAY<br>'
                  '<b>QUESTION:</b> On Motion to Suspend the Rules and Pass<br>'
                  '<time datetime="2026-12-07">December 7</time>'
                  '<table><caption>Votes by party</caption><tr><td>155</td><td>54</td></tr></table>'
                  '<script>misleading figure</script></body></html>')
        page.flush()
        self.assertEqual(page.blocks, ["Bill 11 2/3 YEA-AND-NAY", "QUESTION: On Motion to Suspend the Rules and Pass",
                                       "2026-12-07 December 7", "Votes by party", "155 54"])

    @patch("note_writer.source_records.requests.get")
    def test_cross_host_redirect_does_not_fetch_new_destination(self, get):
        response = MagicMock(
            is_redirect=True, headers={"Location": "https://other.example/different"}
        )
        get.return_value.__enter__.return_value = response
        self.assertEqual(
            publisher_text(C, {"example.org", "other.example"}),
            ("outside_selected_hosts", []),
        )
        get.assert_called_once()
        self.assertEqual(publisher_text("https://[", set()), ("invalid_url", []))

    @patch("note_writer.source_records.requests.get")
    def test_json_capture_preserves_original_numeric_evidence(self, get):
        document = '[{"year":2025,"value":4002587541846.01}]'
        response = get.return_value.__enter__.return_value
        response.is_redirect = False
        response.status_code = 200
        response.headers = {"Content-Type": "application/json; charset=utf-8"}
        response.iter_content.return_value = [document.encode()]
        self.assertEqual(publisher_text(C, {"example.org"}), ("available", [document]))
        response.iter_content.return_value = [b" " * 24001]
        self.assertEqual(publisher_text(C, {"example.org"}), ("json_too_large", []))

    @patch("note_writer.source_records.requests.get")
    def test_openalex_abstract_restores_repeated_words_in_position_order(self, get):
        response = get.return_value.__enter__.return_value
        response.is_redirect = False
        response.status_code = 200
        response.headers = {"Content-Type": "application/json"}
        url = "https://api.openalex.org/works/W123"
        response.iter_content.return_value = [
            b'{"title":"Income","abstract_inverted_index":{"rose.":[3],"Income":[0,2],"fell.":[1]}}'
        ]
        self.assertEqual(
            publisher_text(url, {"api.openalex.org"}),
            ("available", ["Income", "Income fell. Income rose."]),
        )

    @patch("note_writer.source_records.run_xurl")
    def test_official_api_uses_returned_author_and_long_text_ignores_withheld(
        self, run
    ):
        run.return_value = {
            "data": [
                {
                    "id": "77",
                    "author_id": "3",
                    "text": "short",
                    "created_at": "now",
                    "note_tweet": {"text": "The full original."},
                },
                {"id": "78", "withheld": {"country_codes": ["X"]}, "text": "hidden"},
            ],
            "includes": {"users": [{"id": "3", "username": "actual"}]},
        }
        self.assertEqual(
            x_texts({"77", "78"}),
            {
                "77": {
                    "author": "actual",
                    "posted_utc": "now",
                    "text": "The full original.",
                }
            },
        )
        self.assertTrue(run.call_args.args[0][1].startswith("/2/tweets?"))
        run.return_value = {"data": [{"id": "99", "text": "wrong"}]}
        with self.assertRaises(ValueError):
            x_texts({"77"})

    @patch("note_writer.source_records.x_texts")
    def test_online_lookup_limits_external_ids_and_can_continue_on_error(self, lookup):
        lookup.return_value = {"77": {"text": "official"}}
        counts = {}
        result = official_x_records(
            "8",
            [
                C,
                "https://x.com/me/status/8",
                A,
                A,
                B,
                "https://x.com/c/status/79",
                "https://x.com/d/status/80",
            ],
            counts,
        )
        self.assertEqual(list(lookup.call_args.args[0]), ["77", "78", "79"])
        self.assertEqual(
            counts,
            {"eligible": 4, "requested": 3, "returned": 1, "lookup_failed": False},
        )
        self.assertEqual(result, [{"url": A, "type": "X post", "text": "official"}])
        lookup.side_effect = RuntimeError("failed")
        self.assertEqual(official_x_records("8", [A], counts), [])
        self.assertTrue(counts["lookup_failed"])

    def test_each_condition_only_sees_its_cited_sources_and_preserves_prose(self):
        text = "A calendar " + A + " shows dates " + C + "."
        donor = "Another " + B + " site https://different.org/page"
        calls = []

        def judge(desc, draft, images, source_records):
            calls.append((draft, tuple(r["url"] for r in source_records)))
            return any(r["url"] == A for r in source_records)

        pages = {
            C: ("available", ["March dates."]),
            "https://different.org/page": ("available", ["No dates."]),
        }
        with patch("validate_source_records._verify_note", side_effect=judge):
            res = compare(
                "101",
                "9",
                text,
                donor,
                "target",
                (),
                {"77": {"text": "first"}, "78": {"text": "second"}},
                pages,
            )
        self.assertCountEqual(
            calls,
            [
                (text, ()),
                (text, (A, C)),
                ("A calendar " + B + " shows dates https://different.org/page.", ()),
                (
                    "A calendar " + B + " shows dates https://different.org/page.",
                    (B, "https://different.org/page"),
                ),
            ],
        )
        self.assertEqual(res["intact"]["verdicts"], {"links": False, "records": True})
        self.assertEqual(
            res["substituted"]["verdicts"], {"links": False, "records": False}
        )
        self.assertEqual(records_for("77", [A], "", {"77": {"text": "self"}}, {}), [])
        self.assertEqual(
            summarize([{"conditions": res}, {}])["intact"]["selected_notes"], 2
        )
        res["intact"]["verdicts"]["links"] = "Timeout"
        self.assertEqual(
            summarize([{"conditions": res}])["intact"]["paired_with_any_source_text"], 0
        )

    def test_donor_requires_different_post_links_and_topic(self):
        texts = {
            "11": "Lanterns " + A,
            "12": "Lemonade " + A.replace("first", "renamed"),
            "13": "Lanterns " + B,
            "14": "Snowfall " + B,
            "15": "Lemonade " + B,
        }
        owners = {"11": "1", "12": "2", "13": "3", "14": "1", "15": "4"}
        self.assertEqual(donor_for("11", texts, owners), "15")
        self.assertTrue(
            x_only(Observation("11", "1", "a", 1, 1, (), True, texts["11"]))
        )
        self.assertFalse(
            x_only(Observation("11", "77", "a", 1, 1, (), True, texts["11"]))
        )
        self.assertFalse(
            x_only(Observation("11", "1", "a", 1, 1, (), True, texts["11"] + " " + C))
        )
