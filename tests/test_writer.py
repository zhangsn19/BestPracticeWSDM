from unittest import TestCase
from unittest.mock import patch

from data_models import Media, Post, PostWithContext
from note_writer.write_note import research_post_and_write_note


class WriterSmokeTest(TestCase):
    def setUp(self):
        self.post = PostWithContext(
            post=Post(
                post_id="fixture",
                author_id="fixture",
                created_at="2026-12-06T00:00:00Z",
                text="The fictional library opens on Monday.",
                media=[],
            )
        )
        self.draft = {
            "decision": "WRITE NOTE",
            "note_text": "The library calendar lists Tuesday. https://example.org/calendar",
            "misleading_tags": ["factual_error"],
        }
        mock = patch("note_writer.write_note.get_grok_search_json_response")
        self.addCleanup(mock.stop)
        self.search = mock.start()

    def test_verified_note_passes(self):
        self.search.side_effect = [self.draft, {"supported": True}]
        result = research_post_and_write_note(self.post)
        self.assertEqual(result.note.note_text, self.draft["note_text"])
        self.assertEqual(self.search.call_count, 2)

    def test_recover_encoding_before_evidence_review_and_preserve_url(self):
        from note_writer.write_note import readable_draft

        url = "https://example.org/café"
        prose = "Le début d’une blague. C’est « contagieux »."
        for encoding in ("latin-1", "cp1252"):
            with self.subTest(encoding=encoding):
                self.search.reset_mock()
                raw = prose.encode("utf-8").decode(encoding) + " " + url
                self.search.side_effect = [dict(self.draft, note_text=raw), {"supported": True}]
                result = research_post_and_write_note(self.post)
                self.assertEqual(result.note.note_text, prose + " " + url)
                self.assertIn(prose, self.search.call_args.args[0])
        for clean in ("São Paulo · Éditions", "عربي — 日本語", "SOLOQ · LOS XOKEROS", prose):
            self.assertEqual(readable_draft(clean), clean)
        self.assertIsNone(readable_draft("Texte. https://example.org/dÃ©but"))
        self.assertIsNone(readable_draft("不可恢复 \ufffd"))
        self.search.side_effect = [dict(self.draft, note_text="不可恢复 \ufffd " + url)]
        self.assertEqual(research_post_and_write_note(self.post).refusal, "DRAFT FAILED TEXT ENCODING CHECK")

    def test_revision_citation_scope_uses_search_and_independent_verification(self):
        from data_models import ProposedMisleadingNote

        old = ProposedMisleadingNote(post_id="fixture", note_text="Earlier https://example.org/original", misleading_tags=[])
        self.search.side_effect = [self.draft, self.draft, {"supported": False}, self.draft, {"supported": True}]
        control = research_post_and_write_note(self.post, rejected=old, revision_source_scope="original")
        self.assertEqual(control.refusal, "REVISION ADDED UNVERIFIED URL")
        rejected = research_post_and_write_note(self.post, rejected=old, revision_source_scope="expand")
        self.assertEqual(rejected.refusal, "DRAFT FAILED EVIDENCE CHECK")
        accepted = research_post_and_write_note(self.post, rejected=old, revision_source_scope="expand")
        self.assertEqual(accepted.note.note_text, self.draft["note_text"])
        for index in (0, 1, 3):
            self.assertTrue(self.search.call_args_list[index].kwargs["search"])
        self.assertNotIn("earlier_draft", self.search.call_args_list[-1].args[0])

    def test_challenger_model_does_not_change_independent_verifier(self):
        self.search.side_effect = [self.draft, {"supported": True}]
        result = research_post_and_write_note(self.post, research_model="challenger")
        self.assertIsNotNone(result.note)
        write, verify = self.search.call_args_list
        self.assertEqual(write.kwargs["model_override"], "challenger")
        self.assertIsNone(verify.kwargs.get("model_override"))

    def test_revision_feedback_guides_rewrite_only(self):
        from data_models import ProposedMisleadingNote

        old = ProposedMisleadingNote(post_id="fixture", note_text=self.draft["note_text"], misleading_tags=[])
        self.search.side_effect = [self.draft, {"supported": True}]
        result = research_post_and_write_note(
            self.post, rejected=old, claim_first=True, revision_hint="Check the stated scope."
        )
        self.assertIsNotNone(result.note)
        rewrite, verify = self.search.call_args_list
        self.assertIn("Check the stated scope.", rewrite.args[0])
        self.assertNotIn("Check the stated scope.", verify.args[0])

    def test_open_citations_changes_only_verification(self):
        from rsi import ResearchStrategy

        old = ResearchStrategy("")
        self.assertNotIn("open_citations", old.encode())
        experimental = ResearchStrategy("", open_citations=True)
        self.assertEqual(ResearchStrategy.decode(experimental.encode()), experimental)
        self.search.side_effect = [self.draft, {"supported":False}]
        self.assertIsNone(research_post_and_write_note(self.post,open_citations=True).note)
        write,verify=self.search.call_args_list
        self.assertNotIn("open the full cited URL",write.args[0])
        self.assertIn("open the full cited URL",verify.args[0])

    @patch("note_writer.reader_sources.fetch_excerpt")
    def test_cited_status_text_only_reaches_enabled_verifier(self, fetch):
        from rsi import ResearchStrategy
        from rsi_feedback import design

        base = ResearchStrategy("Trace the claim.", open_citations=True)
        self.assertNotIn("use_cited_excerpts", base.encode())
        with patch("rsi_feedback.get_grok_search_json_response", return_value={
            "dimension": "use_cited_excerpts", "change": "on", "hypothesis": "Check attribution."
        }):
            encoded, _, _ = design(base, {base}, [], {}, {}, [])
        self.assertEqual(
            ResearchStrategy.decode(encoded),
            ResearchStrategy("Trace the claim.", open_citations=True, use_cited_excerpts=True),
        )
        url = "https://x.com/author/status/123"
        draft = dict(self.draft, note_text="The library calendar lists Tuesday. " + url)
        fetch.return_value = {"source_post": url, "excerpt": "Official reading room schedule."}
        self.search.side_effect = [draft, {"supported": True}, draft, {"supported": False}]

        self.assertIsNotNone(research_post_and_write_note(self.post).note)
        fetch.assert_not_called()
        counts = {}
        result = research_post_and_write_note(self.post, use_cited_excerpts=True, excerpt_counts=counts)
        fetch.assert_called_once_with(url, verify_status_id=True)
        self.assertEqual(result.refusal, "DRAFT FAILED EVIDENCE CHECK")
        self.assertEqual(counts, {"eligible": 1, "requested": 1, "returned": 1, "errors": 0})
        prompts = [call.args[0] for call in self.search.call_args_list]
        self.assertTrue(all("Official reading room schedule." not in prompt for prompt in prompts[:-1]))
        self.assertIn("Official reading room schedule.", prompts[-1])

    @patch("note_writer.source_records.run_xurl")
    def test_official_source_record_only_reaches_enabled_independent_verifier(self, run):
        from rsi import ResearchStrategy
        from rsi_feedback import design

        base = ResearchStrategy("Check sources.")
        self.assertNotIn("use_official_x_records", base.encode())
        with patch("rsi_feedback.get_grok_search_json_response", return_value={
            "dimension": "use_official_x_records", "change": "on", "hypothesis": "Verify attribution."
        }):
            encoded, _, _ = design(base, {base}, [], {}, {}, [])
        self.assertEqual(ResearchStrategy.decode(encoded), ResearchStrategy("Check sources.", use_official_x_records=True))
        draft = dict(self.draft, note_text="The reading room opens on Tuesday. https://x.com/library/status/123")
        run.return_value = {"data": [{"id": "123", "text": "The doors open next Tuesday.", "created_at": "2026-12-05"}]}
        self.search.side_effect = [draft, {"supported": True}, draft, {"supported": False}]
        self.assertIsNotNone(research_post_and_write_note(self.post).note)
        run.assert_not_called()
        counts = {}
        result = research_post_and_write_note(self.post, use_official_x_records=True, record_counts=counts)
        self.assertEqual(result.refusal, "DRAFT FAILED EVIDENCE CHECK")
        self.assertEqual(counts, {"requested": 1, "eligible": 1, "returned": 1, "lookup_failed": False})
        run.assert_called_once()
        prompts = [c.args[0] for c in self.search.call_args_list]
        self.assertIn("The doors open next Tuesday.", prompts[-1])
        self.assertTrue(all("The doors open next Tuesday." not in p for p in prompts[:-1]))

    def test_unsupported_note_is_skipped(self):
        self.search.side_effect = [self.draft, {"supported": False}]
        self.assertEqual(
            research_post_and_write_note(self.post).refusal, "DRAFT FAILED EVIDENCE CHECK"
        )

    def test_sampled_stills_reach_both_research_and_verification(self):
        frames = (("Original post, sampled still at 1.0s; audio unavailable.", "data:image/jpeg;base64,fixture"),)
        self.search.side_effect = [self.draft, {"supported": False}]
        result = research_post_and_write_note(self.post, image_inputs=frames)
        self.assertEqual(result.refusal, "DRAFT FAILED EVIDENCE CHECK")
        self.assertEqual([c.kwargs["images"] for c in self.search.call_args_list], [frames, frames])

    def test_bad_format_skips_second_search(self):
        for draft in ("No citation", "x" * 281 + " https://example.org/calendar"):
            with self.subTest(draft=draft):
                self.search.reset_mock()
                self.search.return_value = dict(self.draft, note_text=draft)
                result = research_post_and_write_note(self.post)
                self.assertEqual(result.refusal, "DRAFT FAILED FORMAT CHECK")
                self.search.assert_called_once()

    def test_no_note_skips_second_search(self):
        self.search.return_value = {"decision": "NO NOTE NEEDED"}
        self.assertEqual(research_post_and_write_note(self.post).refusal, "NO NOTE NEEDED")
        self.search.assert_called_once()

    def test_source_record_restricts_citations_and_verifies_independently(self):
        library_url = "https://example.org/calendar"
        record = {
            "decision": "WRITE NOTE",
            "post_claim": "The library opens on Monday.",
            "material_difference": "The first opening is Tuesday.",
            "sources": [{"url": library_url, "support": "Tuesday is the first open day."}],
        }
        for supported in (False, True):
            with self.subTest(supported=supported):
                self.search.reset_mock()
                self.search.side_effect = [record, self.draft, {"supported": supported}]
                result = research_post_and_write_note(self.post, separate_research=True)
                self.assertEqual(result.note is not None, supported)
                research, compose, verify = self.search.call_args_list
                self.assertTrue(research.kwargs.get("search", True))
                self.assertFalse(compose.kwargs["search"])
                self.assertTrue(verify.kwargs.get("search", True))
                self.assertNotIn(record["sources"][0]["support"], verify.args[0])
        self.search.reset_mock()
        wrong_source = self.draft["note_text"].replace(library_url, library_url + "-other")
        self.search.side_effect = [record, dict(self.draft, note_text=wrong_source)]
        rejected = research_post_and_write_note(self.post, separate_research=True)
        self.assertIsNone(rejected.note)
        self.assertEqual(rejected.draft, wrong_source)
        self.assertEqual(self.search.call_count, 2)

    def test_composition_uses_exact_selected_record_urls(self):
        url = "https://example.org/report?date=2026-01-09&lang=es"
        record = dict(decision="WRITE NOTE", post_claim="Monday", material_difference="Tuesday",
                      sources=[dict(url="https://example.org/a", support="Context"), dict(url=url, support="Tuesday")])
        draft = dict(self.draft, note_text="The first day is Tuesday.", source_ids=["2", "2"])
        self.search.side_effect = [record, draft, {"supported": True}]
        result = research_post_and_write_note(self.post, separate_research=True)
        self.assertEqual(result.note.note_text, draft["note_text"] + " " + url)
        for bad in [dict(draft, source_ids=["3"]), dict(draft, source_ids=[]),
                    dict(draft, note_text="Other https://example.org/unverified")]:
            self.search.side_effect = [record, bad]
            result = research_post_and_write_note(self.post, separate_research=True)
            self.assertEqual(result.refusal, "DRAFT CITATION OUTSIDE RESEARCH RECORD")

    def test_research_abstention_and_malformed_response(self):
        for record, refusal in (
            ({"decision": "NO NOTE NEEDED"}, "NO NOTE NEEDED"),
            ({"decision": "WRITE NOTE", "post_claim": "one", "material_difference": "two",
              "sources": []}, "NOT ENOUGH EVIDENCE"),
            ({"decision": "WRITE NOTE"}, None),
        ):
            with self.subTest(record=record):
                self.search.reset_mock()
                self.search.return_value = record
                result = research_post_and_write_note(self.post, separate_research=True)
                self.assertIsNone(result.note)
                self.assertIsNone(result.draft)
                self.assertEqual(result.refusal, refusal)
                self.assertEqual(result.error is not None, refusal is None)
                self.search.assert_called_once()

    def test_experimental_search_route_supplies_leads_only_to_research(self):
        self.search.side_effect = [
            {"queries": ["opening calendar", "opening calendar", "library archive"]},
            {"url": "https://example.org/archive", "finding": "archived lead"},
            {"url": "", "finding": ""}, self.draft, {"supported": False},
        ]
        leads = []
        counts = {}
        result = research_post_and_write_note(self.post, search_recipe="Look for dated schedules.", research_urls=leads, query_counts=counts)
        self.assertEqual(counts, {"planned": 2, "completed": 2, "returned_urls_with_page_action": 0})
        self.assertEqual(leads, ["https://example.org/archive"])
        self.assertEqual(result.refusal, "DRAFT FAILED EVIDENCE CHECK")
        plan, lookup1, lookup2, write, verify = self.search.call_args_list
        self.assertFalse(plan.kwargs["search"])
        self.assertIn("opening calendar", lookup1.args[0])
        self.assertIn("library archive", lookup2.args[0])
        self.assertIn("archived lead", write.args[0])
        self.assertNotIn("archived lead", verify.args[0])

    def test_provider_failure_never_produces_note(self):
        self.search.side_effect = [self.draft, TimeoutError()]
        result = research_post_and_write_note(self.post)
        self.assertIsNone(result.note)
        self.assertEqual(result.error, "Evidence check failed (TimeoutError)")

    def test_reader_queries_reach_planner_and_do_not_route_raw_clues_to_verification(self):
        clue = "fictional reader clue"
        self.post.note_request_suggestions = [{"suggestion":clue}]
        self.search.side_effect = [
            {"queries":["public catalogue"]},{"url":"https://example.org/archive","finding":"retrieved finding"},
            self.draft,{"supported":True},
        ]
        self.assertIsNotNone(research_post_and_write_note(self.post, reader_query=True).note)
        prompts = [c.args[0] for c in self.search.call_args_list]
        self.assertEqual([clue in p for p in prompts],[True,False,False,False])
        self.assertIn("retrieved finding",prompts[2])
        self.assertNotIn("retrieved finding",prompts[3])
        self.post.note_request_suggestions = []
        self.search.reset_mock()
        self.search.side_effect = [self.draft,{"supported":False}]
        self.assertIsNone(research_post_and_write_note(self.post, reader_query=True).note)
        self.assertEqual(self.search.call_count,2)

    def test_reader_leads_only_reach_research_when_enabled(self):
        self.post.note_request_suggestions = [{"suggestion": "fictional reader observation"}]
        self.search.side_effect = [self.draft, {"supported": True}, self.draft, {"supported": True}]
        self.assertIsNotNone(research_post_and_write_note(self.post).note)
        self.assertIsNotNone(research_post_and_write_note(self.post, use_request_suggestions=True).note)
        prompts = [call.args[0] for call in self.search.call_args_list]
        self.assertEqual(["fictional reader observation" in p for p in prompts], [False, False, True, False])

    def test_request_sources_hidden_from_independent_verification(self):
        self.post.note_request_suggestions = [{"suggestion": "Check holiday hours",
                                               "source_link": "https://x.com/city/status/22"}]
        self.post.suggested_source_links_with_counts = [{"url": "https://example.org/lead", "count": "878787"}]
        self.search.side_effect = [self.draft, {"supported": True}]
        result = research_post_and_write_note(self.post, use_request_suggestions=True)
        first, verify = [call.args[0] for call in self.search.call_args_list]
        for term in ("Check holiday hours", "https://x.com/city/status/22", "https://example.org/lead"):
            self.assertIn(term, first)
            self.assertNotIn(term, verify)
            self.assertNotIn(term, result.context_description)
        self.assertNotIn("878787", first)
        self.assertIn("https://example.org/calendar", verify)

    def test_visual_trial_checks_same_scoped_media_in_both_passes(self):
        photo = "https://pbs.twimg.com/media/example"
        poster = "https://pbs.twimg.com/ext_tw_video_thumb/example"
        self.post.post.media = [Media(media_key="a", media_type="photo", url=photo),
                                Media(media_key="b", media_type="photo", url="https://example.org/image")]
        self.post.quoted_post = self.post.post.model_copy(update={"media":[
            Media(media_key="c", media_type="video", url="https://video.twimg.com/file",
                  preview_image_url=poster)]})
        self.search.side_effect = [self.draft, {"supported": True}, self.draft, {"supported": False}]
        self.assertIsNotNone(research_post_and_write_note(self.post).note)
        self.assertIsNone(research_post_and_write_note(self.post, use_attached_media=True).note)
        inputs=[c.kwargs["images"] for c in self.search.call_args_list]
        self.assertEqual(inputs[:2], [(), ()])
        self.assertEqual(inputs[2],inputs[3])
        self.assertEqual([entry[1] for entry in inputs[2]],[photo,poster])
        self.assertIn("Quoted post",inputs[2][1][0])
        self.assertIn("preview frame",inputs[2][1][0])
