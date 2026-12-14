import json
from unittest import TestCase
from unittest.mock import patch

import compete
from data_models import NoteResult, Post, PostWithContext, ProposedMisleadingNote
from draft import Draft
from note_writer.write_note import NO_NOTE_NEEDED, NOT_ENOUGH_EVIDENCE, research_post_and_write_note


class AbstentionReasonTest(TestCase):
    def setUp(self):
        self.post = PostWithContext(post=Post(
            post_id="fixture", author_id="author", created_at="2026-12-06T00:00:00Z",
            text="Private fixture post", media=[],
        ))
        self.old = ProposedMisleadingNote(
            post_id="fixture", note_text="Earlier draft https://example.org/report", misleading_tags=[],
        )
        self.model = self.enterContext(patch("note_writer.write_note.get_grok_search_json_response"))
        self.log = self.enterContext(patch("compete.record"))
        self.evaluate = self.enterContext(patch("compete.evaluate"))

    def test_each_decision_stage_requests_and_returns_one_code(self):
        record = {
            "decision": "WRITE NOTE", "post_claim": "Monday", "material_difference": "Tuesday",
            "sources": [{"url": "https://example.org/report", "support": "Tuesday"}],
            "abstention_reason": "",
        }
        for options, earlier, reason in (
            ({}, [], "no_checkable_claim"),
            ({"separate_research": True}, [], "already_accurate"),
            ({"separate_research": True}, [record], "context_sufficient"),
            ({"rejected": self.old}, [], "opinion_or_satire"),
            ({"rejected": self.old, "revision_source_scope": "original"}, [], "already_accurate"),
            ({"rejected": self.old, "revision_source_scope": "expand"}, [], "context_sufficient"),
        ):
            with self.subTest(options=options, reason=reason):
                self.model.reset_mock()
                self.model.side_effect = [*earlier, {"decision": NO_NOTE_NEEDED, "abstention_reason": reason}]
                result = research_post_and_write_note(self.post, **options)
                self.assertEqual(result.refusal, NO_NOTE_NEEDED)
                self.assertEqual(result.abstention_reason, reason)
                self.assertIsNone(result.note)
                self.assertIsNone(result.draft)
                self.assertEqual(self.model.call_count, len(earlier) + 1)
                prompt, schema = self.model.call_args.args
                self.assertIn("abstention_reason", prompt)
                self.assertIn("abstention_reason", schema["required"])
                codes = schema["properties"]["abstention_reason"]["enum"]
                self.assertIn(reason, codes)
                self.assertIn("", codes)

    def test_draft_attempt_records_only_an_allowed_code_and_preserves_outcome(self):
        for response, expected in (
            ({"abstention_reason": "already_accurate"}, "already_accurate"),
            ({}, "unspecified"),
            ({"abstention_reason": "Private free text"}, "unspecified"),
            ({"abstention_reason": ["already_accurate"]}, "unspecified"),
            ({"abstention_reason": ""}, "unspecified"),
        ):
            with self.subTest(response=response):
                self.model.return_value = {"decision": NO_NOTE_NEEDED, **response}
                result = research_post_and_write_note(self.post, separate_research=True)
                self.assertEqual(result.abstention_reason, expected)
                draft = compete.assess(self.post, None, mode="public")
                self.assertEqual(draft.outcome, NO_NOTE_NEEDED)
                self.assertEqual(draft.abstention_reason, expected)
                self.assertFalse(draft.generated)
                event = self.log.call_args.kwargs
                self.assertEqual(event["event"], "draft_attempt")
                self.assertEqual(event["outcome"], NO_NOTE_NEEDED)
                self.assertEqual(event["abstention_reason"], expected)
                self.assertNotIn("Private", json.dumps(event))
        self.evaluate.assert_not_called()

    def test_other_outcomes_do_not_carry_a_reason(self):
        self.assertIsNone(NoteResult().abstention_reason)
        self.assertIsNone(Draft("error").abstention_reason)
        self.model.return_value = {"decision": NOT_ENOUGH_EVIDENCE, "abstention_reason": "already_accurate"}
        draft = compete.assess(self.post, None)
        self.assertEqual(draft.outcome, NOT_ENOUGH_EVIDENCE)
        self.assertIsNone(draft.abstention_reason)
        self.assertNotIn("abstention_reason", self.log.call_args.kwargs)
        self.evaluate.assert_not_called()

        self.model.side_effect = [
            {"decision": "WRITE NOTE", "note_text": self.old.note_text,
             "misleading_tags": ["factual_error"], "abstention_reason": "already_accurate"},
            {"supported": False},
        ]
        result = research_post_and_write_note(self.post)
        self.assertEqual(result.refusal, "DRAFT FAILED EVIDENCE CHECK")
        self.assertIsNone(result.abstention_reason)
        prompt, schema = self.model.call_args.args
        self.assertNotIn("abstention_reason", prompt)
        self.assertNotIn("abstention_reason", schema["properties"])
