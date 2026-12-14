import json
from datetime import UTC, datetime
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

from data_models import Media, Post, PostWithContext, ProposedMisleadingNote
from note_writer import agent_panel as panel


def item(pid, text):
    return Post(post_id=pid, author_id="a", text=text, created_at=datetime.now(UTC), media=[])


class AgentPanelTests(TestCase):
    def setUp(self):
        self.post = PostWithContext(
            post=item("3", "All residents can enter."),
            quoted_post=item("2", "Entrance update."), in_reply_to_post=item("1", "Who qualifies?"),
            note_request_suggestions=[{"suggestion": "READER_INPUT"}],
            suggested_source_links_with_counts=[{"url": "https://reader.example/hint"}],
        )
        self.post.post.media.append(Media(media_key="abc", media_type="video",
                                          preview_image_url="https://pbs.twimg.com/media/frame.jpg"))
        self.note = ProposedMisleadingNote(
            post_id="3", note_text="Entry requires a pass. https://venue.example/rules",
            misleading_tags=["missing_important_context"],
        )
        self.claim = {"wording": "Entry requires a pass.", "evidence": [
            {"source": "https://venue.example/rules", "location": "passage 1",
             "excerpt": "Only pass holders may enter."}
        ]}
        self.audit = {
            "claim_verdict": "supported",
            "claim_review": {"verdict": "supported", "subject_match": "established", "claims": [self.claim]},
            "score": "PRIVATE_SCORE", "cited_finding": "WRITER_HINT",
        }
        self.context = dict(verdict="potentially_misleading", author_meaning="Unconditional eligibility",
                            reason="The venue lists a restriction.")
        self.critic = dict(verdict="supported", decisive_evidence="passage 1", reason="The rule applies here.")
        self.judge = dict(verdict="approve", reason="Visitors learn what they must bring.")
        self.ask = self.enterContext(patch.object(panel, "get_grok_search_json_response"))

    def run_panel(self, *responses):
        self.ask.reset_mock()
        self.ask.side_effect = responses
        return panel.review(self.post, self.note, self.audit, model="mock-model")

    def test_three_requests_blind_context_independent_critic_and_exact_judgment(self):
        self.assertEqual(self.run_panel(self.context, self.critic, self.judge), "approved")
        self.assertEqual(self.ask.call_count, 3)
        requests = self.ask.call_args_list
        self.assertEqual([r.kwargs["search"] for r in requests], [True, False, False])
        for r in requests:
            self.assertEqual(r.kwargs["model_override"], "mock-model")
            self.assertIn("preview frame", r.kwargs["images"][0][0])
            for hidden in ("PRIVATE_SCORE", "WRITER_HINT", "READER_INPUT", "reader.example"):
                self.assertNotIn(hidden, r.args[0])
        original, challenge, decision = [json.loads(r.args[0].split("\n")[-1]) for r in requests]
        self.assertEqual(set(original), {"post", "quoted_post", "in_reply_to_post"})
        self.assertNotIn(self.claim["wording"], requests[0].args[0])
        self.assertNotIn("venue.example", requests[0].args[0])
        self.assertEqual(challenge, {"original": original, "note": self.note.note_text, "claims": [self.claim]})
        self.assertEqual(decision, dict(challenge, context=self.context, critic=self.critic))
        self.assertEqual(self.audit["agent_panel"], {
            "context": self.context, "critic": self.critic, "judge": self.judge, "decision": "approved",
            "draft_hash": sha256(self.note.note_text.encode()).hexdigest(),
        })

    def test_clear_interpretation_or_evidence_veto_cannot_be_overridden(self):
        for role, verdict, count in (
            ("context", "accurate_in_context", 1), ("context", "no_factual_assertion", 1),
            ("context", "unresolved", 1), ("critic", "scope_mismatch", 2),
            ("critic", "unsupported", 2), ("critic", "unresolved", 2),
            ("judge", "withhold", 3), ("judge", "unresolved", 3),
        ):
            with self.subTest(role=role, verdict=verdict):
                votes = [self.context, self.critic, self.judge]
                votes[count - 1] = dict(votes[count - 1], verdict=verdict)
                self.assertEqual(self.run_panel(*votes), "withhold")
                self.assertEqual(self.ask.call_count, count)
                self.assertEqual(self.audit["reason"], "panel_" + role)
                self.assertEqual(self.audit["agent_panel"][role], votes[count - 1])
                if role != "judge":
                    self.assertNotIn("judge", self.audit["agent_panel"])

    def test_parallel_reviewers_keep_independent_vetoes(self):
        from threading import Barrier
        barrier = Barrier(2, timeout=3)

        def vote(prompt, schema, **kwargs):
            self.assertIsNot(schema, panel.JUDGE)
            barrier.wait()
            return self.context if schema is panel.CONTEXT else dict(self.critic, verdict="unsupported")

        self.ask.side_effect = vote
        self.assertEqual(panel.review(self.post, self.note, self.audit, parallel=True), "withhold")
        self.assertEqual(self.audit["reason"], "panel_critic")
        self.assertEqual(self.ask.call_count, 2)

    def test_explicit_veto_without_a_quote_is_final(self):
        critic = dict(verdict="unsupported", decisive_evidence="", reason="No statement about entry.")
        self.assertEqual(self.run_panel(self.context, critic, self.judge), "withhold")
        self.assertEqual(self.ask.call_count, 2)

    def test_missing_or_failed_prior_verification_never_asks_model(self):
        for bad in (None, {}, {"verdict": "supported"}, dict(self.audit["claim_review"], claims=[]),
                    dict(self.audit["claim_review"], claims=[{"wording": "A", "evidence": []}]),
                    dict(self.audit["claim_review"], subject_match="different")):
            with self.subTest(bad=bad), patch.dict(self.audit, claim_review=bad):
                self.assertEqual(self.run_panel(), "withhold")
                self.assertEqual(self.audit["reason"], "panel_missing_evidence")
                self.ask.assert_not_called()
        self.note.post_id = "9"
        self.assertEqual(self.run_panel(), "withhold")
        self.ask.assert_not_called()

    def test_incomplete_or_failed_response_is_not_an_approval_and_redacts_transport_error(self):
        for bad in (None, {}, {"verdict": "approve"}, dict(self.judge, reason=" "),
                    dict(self.judge, verdict=True), TimeoutError("SECRET_INPUT")):
            with self.subTest(bad=bad):
                self.assertEqual(self.run_panel(self.context, self.critic, bad), "retry")
                self.assertEqual(self.audit["reason"], "panel_judge_error")
                self.assertNotIn("SECRET_INPUT", str(self.audit))
                self.assertNotIn("judge", self.audit["agent_panel"])
                self.assertEqual(self.audit["agent_panel"]["critic"], self.critic)
