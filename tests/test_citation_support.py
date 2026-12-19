from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from note_writer import citation_support as support


class CitationSupportTests(TestCase):
    def setUp(self):
        self.a, self.b = "https://league.example/roster", "https://league.example/scores"
        self.note = f"Ana was listed in Master. The final score was 3–2. {self.a} {self.b}"
        self.records = [
            {"url": self.a, "type": "official table", "passages": ["Player Ana | rank Master"]},
            {"url": self.b, "type": "PDF", "pages": [{"page": 3, "text": "Final: Azul 3–2 Verde"}]},
        ]
        self.valid = {
            "verdict": "supported", "subject_match": "established",
            "material_correction": "The roster gives Ana's actual listed rank.",
            "explanation": "Both the roster and final score refer to the same event.",
            "claims": [
                {"wording": "Ana was listed in Master.", "evidence": [
                    {"source": self.a, "location": "passage 1", "excerpt": "Player Ana | rank Master"}]},
                {"wording": "The final score was 3–2.", "evidence": [
                    {"source": self.b, "location": "page 3", "excerpt": "Azul 3–2 Verde"}]},
            ],
        }
        self.model = self.enterContext(patch.object(support, "get_grok_search_json_response"))

    def check(self, result, records=None, *, images=()):
        self.model.return_value = result
        audit = {}
        verdict = support.review_claims("The original post", self.note, self.records if records is None else records,
                                        images, audit)
        return verdict, audit

    def test_parallel_capture_still_requires_each_source(self):
        from threading import Barrier
        barrier = Barrier(2, timeout=3)

        def capture(url, *args):
            barrier.wait()
            return self.records[0] if url == self.a else None

        with patch.object(support, "page_capture", side_effect=capture):
            verdict, audit = self.check(self.valid, records=[])
        self.assertEqual(verdict, "insufficient")
        self.assertEqual(audit["citation_capture"][self.b], "unreadable")
        self.model.assert_not_called()

    def test_all_exact_spans_and_mapped_sources_are_required(self):
        self.assertEqual(self.check(self.valid)[0], "supported")
        self.assertFalse(self.model.call_args.kwargs["search"])
        cases = [
            ("quote from another source", {"source": self.a, "location": "passage 1"}, "excerpt_mismatch"),
            ("fabricated quotation", {"excerpt": "Azul 3–1 Verde"}, "excerpt_mismatch"),
            ("wrong page", {"location": "page 2"}, "source_or_location_mismatch"),
            ("homepage substitution", {"source": "https://league.example"}, "source_or_location_mismatch"),
        ]
        for name, edits, reason in cases:
            with self.subTest(name=name):
                result = deepcopy(self.valid)
                result["claims"][1]["evidence"][0].update(edits)
                verdict, audit = self.check(result)
                self.assertEqual((verdict, audit["citation_mismatch"]), ("insufficient", reason))
        result = deepcopy(self.valid)
        result["claims"][1]["wording"] = "score was 3–2."
        verdict, audit = self.check(result)
        self.assertEqual((verdict, audit["citation_mismatch"]), ("insufficient", "unmapped_wording"))

    def test_display_quotes_can_vary_but_excerpts_stay_continuous(self):
        self.note = f"Ana’s rank was “Master”; the final score was 3–2. {self.a} {self.b}"
        self.records[0]["passages"] = ["Ana’s rank was &quot;Master&quot;"]
        result = deepcopy(self.valid)
        result["claims"][0]["wording"] = 'Ana\'s rank was "Master"'
        result["claims"][1]["wording"] = "the final score was 3–2"
        proof = result["claims"][0]["evidence"][0]
        proof["excerpt"] = 'Ana\'s rank was “Master”'
        self.assertEqual(self.check(result)[0], "supported")
        for quote in ('Ana’s ... “Master”', 'Ana’s rank “Master”', 'Ana’s rank was “Junior”'):
            with self.subTest(quote=quote):
                proof["excerpt"] = quote
                verdict, audit = self.check(result)
                self.assertEqual((verdict, audit["citation_mismatch"]), ("insufficient", "excerpt_mismatch"))

    def test_claims_cannot_overlap_reorder_or_drop_quantifiers_and_symbols(self):
        for text, spans in [
            ("The rate is 1.5%.", ["The rate is 1", "5%"]),
            ("The rate is 15%.", ["The rate is 15", "."]),
            ("It was −5.", ["It was", "5."]),
            ("Only Ana won.", ["Ana won.", "Only"]),
            ("Only Ana won.", ["Only Ana", "Ana won."]),
            ("Ana cannot sign.", ["Ana can", "not sign."]),
        ]:
            with self.subTest(text=text, spans=spans):
                self.note = f"{text} {self.a} {self.b}"
                result = deepcopy(self.valid)
                for claim, span in zip(result["claims"], spans, strict=True):
                    claim["wording"] = span
                self.assertEqual(self.check(result)[0], "insufficient")

    def test_single_fresh_extraction_must_match_the_same_records(self):
        bad = deepcopy(self.valid)
        bad["claims"][1]["evidence"][0]["excerpt"] = "Paraphrased result"
        for second, verdict in ((self.valid, "supported"), (bad, "insufficient"),
                                (dict(self.valid, verdict="unsupported"), "unsupported")):
            self.model.reset_mock()
            self.model.side_effect = [bad, second]
            actual, audit = self.check(bad)
            self.assertEqual(actual, verdict)
            self.assertEqual(audit["first_extraction"]["reason"], "excerpt_mismatch")
            self.assertEqual(self.model.call_count, 2)
            self.assertNotIn("Paraphrased result", self.model.call_args.args[0])
            self.assertTrue(self.model.call_args.args[0].endswith(self.model.call_args_list[0].args[0]))
        self.model.reset_mock()
        self.model.side_effect = [dict(bad, verdict="unsupported")]
        self.assertEqual(self.check(bad)[0], "unsupported")
        self.model.assert_called_once()

    def test_linked_percentage_needs_support_for_its_own_denominator(self):
        claims = [{"wording": "12 million accounts include 30% new visitors.",
                   "evidence": [{"excerpt": "There are 12 million accounts."},
                                {"excerpt": "30% of monthly visitors are new."}]}]
        self.assertTrue(support.linked_percentage_missing(claims[0]["wording"], claims))
        self.assertTrue(support.linked_percentage_missing("30% of the 12 million accounts are new.", claims))
        self.assertFalse(support.linked_percentage_missing(
            "There are 12 million accounts. Separately, 30% of site visitors are new.", claims))
        claims[0]["evidence"].append({"excerpt": "Of 12 million accounts, 30.1% are new."})
        self.assertFalse(support.linked_percentage_missing("30% of the 12 million accounts are new.", claims))

    def test_primary_source_must_document_the_main_claim_in_its_body(self):
        def check(source, wording, *, metadata=False):
            claims = deepcopy(self.valid["claims"])
            records = deepcopy(self.records)
            if metadata:
                records[0] = {"url": self.a, "type": "post", "author": "Player Ana | rank Master"}
                claims[0]["evidence"][0]["location"] = "author"
            self.model.return_value = dict(self.valid, primary_source=source, central_claim=wording, claims=claims)
            return support.review_claims("Ana's rank", self.note, records, (), {}, require_primary=True)
        main = self.valid["claims"][0]["wording"]
        self.assertEqual(check(self.a, main), "supported")
        self.assertEqual(check(self.b, main), "insufficient")
        self.assertEqual(check(self.a, "A missing span."), "insufficient")
        self.assertEqual(check(self.a, main, metadata=True), "insufficient")

    def test_an_exact_roster_quote_needs_a_match_to_the_disputed_subject(self):
        for match, expected in (("established", "supported"), ("unresolved", "insufficient"),
                                ("different", "unsupported"), (None, "insufficient")):
            with self.subTest(match=match):
                self.assertEqual(self.check(dict(self.valid, subject_match=match))[0], expected)

    def test_image_keys_are_locations_and_each_source_pair_is_still_checked(self):
        images = (("Original post attachment (photo).", "https://pbs.twimg.com/x"),)
        result = deepcopy(self.valid)
        visual = {"source": "original", "location": "image 1", "excerpt": "Ana's name on the roster"}
        result["claims"][0]["evidence"].append(visual)
        self.assertEqual(self.check(result, images=images)[0], "supported")
        schema = self.model.call_args.args[1]
        claim = schema["properties"]["claims"]["items"]
        fields = claim["properties"]["evidence"]["items"]["properties"]
        self.assertCountEqual(fields["source"]["enum"], [self.a, self.b, "original"])
        self.assertCountEqual(fields["location"]["enum"], ["page 3", "passage 1", "image 1"])
        visual["source"] = self.b
        self.assertEqual(self.check(result, images=images)[1]["citation_mismatch"], "source_or_location_mismatch")

    def test_uninspected_media_and_irrelevant_open_page_do_not_pass(self):
        result = deepcopy(self.valid)
        result["claims"][1]["evidence"][0]["location"] = "image 2"
        self.assertEqual(self.check(result, images=(("Original post attachment (photo).", "https://pbs.twimg.com/x"),))[0],
                         "insufficient")
        self.assertEqual(self.check(dict(self.valid, verdict="unsupported"))[0], "unsupported")
        with patch.object(support, "page_capture", return_value=None):
            self.assertEqual(self.check(self.valid, self.records[:1])[0], "insufficient")

    def test_gateway_collection_requires_the_exact_url_and_omits_the_proposed_note(self):
        def lookup(prompt, schema, page_actions, **kwargs):
            self.assertNotIn("The final score was 3–2.", prompt)
            page_actions.append(opened)
            return {"passages": ["Final: Azul 3–2 Verde"]}
        self.model.side_effect = lookup
        opened = self.a
        self.assertIsNone(support.page_capture(self.b, "Match result?", "review-model"))
        opened = self.b + "#table"
        self.assertEqual(support.page_capture(self.b, "Match result?", "review-model")["type"], "gateway excerpt")
        opened = self.b + "/%E0%B8%81"
        self.assertIsNotNone(support.page_capture(self.b + "/ก", "Match result?", "review-model"))
        self.assertIsNone(support.page_capture(self.b + "/ก?edition=2", "Match result?", "review-model"))

    def test_semantic_or_incomplete_claim_review_blocks_the_formal_send(self):
        from datetime import UTC, datetime

        import public_source_review as final
        from data_models import Post, PostWithContext, ProposedMisleadingNote

        post = PostWithContext(post=Post(post_id="17", author_id="9", text="Ana won 2–1.",
                                         media=[], created_at=datetime.now(UTC)))
        note = ProposedMisleadingNote(post_id="17", note_text=self.note, misleading_tags=["factual_error"])
        def opened(*args, page_actions, **kwargs):
            page_actions.extend([self.a, self.b])
            return True
        with (patch.object(final, "get_original_for_review", return_value=post),
              patch.object(final, "_verify_note", side_effect=opened),
              patch.object(final, "review_claims") as check):
            for outcome, expected in (("unsupported", "withhold"), ("insufficient", "retry"), ("supported", "approved")):
                check.return_value = outcome
                audit = {}
                self.assertEqual(final.review_for_public_send(note, [], audit), expected)
                self.assertEqual(audit["claim_verdict"], outcome)

            def missing_qualifier(original, note, records, images, audit, **kwargs):
                audit["claim_review"] = {"verdict": "insufficient", "explanation": "The source omits the claimed title."}
                return "insufficient"
            check.side_effect = missing_qualifier
            self.assertEqual(final.review_for_public_send(note, [], {}), "withhold")
