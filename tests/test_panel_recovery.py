"""Offline regression tests for the opt-in Paratera reviewer protocol."""
import json
from unittest import TestCase
from unittest.mock import patch

from data_models import Post, PostWithContext, ProposedMisleadingNote
from note_writer import agent_panel as panel
from note_writer import paratera as gateway


class PanelRecoveryTests(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(
            gateway.os.environ, NOTE_PANEL_RECOVERY="1", NOTE_RECOVER_EVIDENCE="1",
            NOTE_MODEL_BASE_URL=gateway.BASE, NOTE_MODEL_API_KEY="test",
        ))
        self.send = self.enterContext(patch.object(gateway, "chat"))
        self.context = {
            "author_meaning": "Open access", "author_spans": ["All may enter."],
            "reason": "Check conditions", "target_kind": "standing_rule", "verdict": "checkable_premise",
        }

    def test_oversized_author_list_is_repaired_once_without_search(self):
        too_many = dict(self.context, author_spans=["one", "two", "three", "four"])
        self.send.side_effect = [json.dumps(too_many), "```json\n" + json.dumps(self.context) + "\n```"]
        result = gateway.answer("test", "Author only", panel.CONTEXT, (), False, None, 45)
        self.assertEqual(result, self.context)
        self.assertEqual([c.args[1] for c in self.send.call_args_list], ["GLM-5.1", gateway.WRITER])
        for call in self.send.call_args_list:
            self.assertFalse(call.kwargs["search"])
            self.assertEqual(call.args[3], ())
            self.assertIn("Author only", call.args[2])

    def test_bounded_media_fallback_preserves_images_on_both_attempts(self):
        images = (("frame", "https://example.org/frame"),)
        shape = panel.synthesis_schema({"C1": {}}, ["All may enter."])
        self.send.side_effect = gateway.requests.Timeout()
        with self.assertRaises(gateway.requests.Timeout):
            gateway.answer("test", "Judge", shape, images, False, None, 45)
        self.assertEqual([c.args[1] for c in self.send.call_args_list], [gateway.SEARCH, "GLM-4.5V"])
        for call in self.send.call_args_list:
            self.assertEqual(call.args[3], images)
            self.assertFalse(call.kwargs["search"])

    def test_partial_veto_survives_malformed_response_without_another_vote(self):
        post = PostWithContext(post=Post(post_id="3", author_id="A", media=[],
                                         text="All may enter.", created_at="2026-01-05T00:00:00Z"))
        note = ProposedMisleadingNote(post_id="3", note_text="Pass required. https://example.org/",
                                      misleading_tags=["missing_important_context"])
        report = {"verdict": "supported", "subject_match": "established", "claims": [
            {"wording": "Pass required.", "evidence": [{"source": "https://example.org/",
                "location": "passage 1", "excerpt": "All visitors need a pass."}]}]}
        coverage = {"C1": {
            "event_link": "same_context", "alignment": "matched", "date_basis": "none", "figures": "none",
            "finding": "supported", "reference": "C1.E1", "reason": "The rule applies to all visitors.",
            "relation": "qualification", "record_kind": "standing_rule", "timing": "time_independent",
            "note_span": "Pass required.", "source_span": "All visitors need a pass.",
        }}
        for replies, reason in [
            ([{"verdict": "no_factual_assertion"}], "panel_context"),
            ([self.context, {"C1": {"finding": "scope_mismatch"}}], "panel_evidence"),
            ([self.context, {"C1": {"finding": "supported", "event_link": "unlinked"}}], "panel_evidence"),
            ([self.context, {"C1": {"alignment": "compatible_labels"}}], "panel_evidence"),
            ([self.context, coverage, {"verdict": "withhold"}], "panel_judge"),
        ]:
            with self.subTest(replies=replies):
                audit = {"claim_verdict": "supported", "claim_review": report}
                self.send.reset_mock()
                self.send.side_effect = [json.dumps(r) for r in replies]
                self.assertEqual(panel.review(post, note, audit), "withhold")
                self.assertEqual(audit["reason"], reason)
                self.assertEqual(self.send.call_count, len(replies))

    def test_numbered_evidence_binds_to_exact_source_and_never_accepts_ranges(self):
        url = "https://example.org/article"
        shape = {"properties": {"supported": {"type": "boolean"}, "scope_checks": {}}}
        with patch.object(gateway, "read_page", return_value="An announcement. Only pass holders may enter."):
            for label, supported in [("@p1.2", True), ("@p2.2", False), ("@p1.1-2", False)]:
                with self.subTest(label=label), patch.dict(gateway.os.environ, NOTE_GLM_REVIEW="1"):
                    item = {"url": url, "excerpt": label}
                    self.send.return_value = json.dumps({"supported": True, "scope_checks": [{"evidence": [item]}]})
                    result = gateway.answer("test", "Check " + url, shape, (), True, [], 20)
                    self.assertEqual(result["supported"], supported)
                    if supported:
                        self.assertEqual(result["scope_checks"][0]["evidence"][0]["excerpt"],
                                         "Only pass holders may enter.")
                    self.assertEqual(self.send.call_args.args[1], gateway.SEARCH)
                    self.assertFalse(self.send.call_args.kwargs["search"])

    def test_direct_record_text_starting_with_a_handle_is_not_a_passage_key(self):
        check = {"url": "https://example.org/article", "excerpt": "@participants are invited."}
        result = {"supported": True, "scope_checks": [{"evidence": [check]}]}
        gateway.expand_passage_ids(result, {"https://example.com": {"@p1.1": "Other text."}}, strict=True)
        self.assertTrue(result["supported"])
        self.assertEqual(check["excerpt"], "@participants are invited.")

    def test_default_and_unrelated_shapes_keep_original_model(self):
        self.send.return_value = json.dumps(self.context)
        with patch.dict(gateway.os.environ, NOTE_PANEL_RECOVERY="0"):
            gateway.answer("test", "Context", panel.CONTEXT, (), False, None, 5)
        self.assertEqual(self.send.call_args.args[1], gateway.WRITER)
        self.send.return_value = '{"verdict":"approve"}'
        gateway.answer("test", "Other", {"properties": {"verdict": {}}}, (), False, None, 5)
        self.assertEqual(self.send.call_args.args[1], gateway.WRITER)
