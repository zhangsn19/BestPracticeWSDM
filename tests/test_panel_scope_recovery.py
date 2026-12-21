"""Exercise the scope instructions and vetoes on the actual offline panel requests."""
from unittest import TestCase
from unittest.mock import patch

from data_models import Post, PostWithContext, ProposedMisleadingNote
from note_writer import agent_panel as panel


class PanelScopeRecoveryTests(TestCase):
    def review(self, assertion, wording, excerpt, *, judge=None, **evidence):
        post = PostWithContext(post=Post(post_id="1", author_id="A", text=assertion, media=[],
                                         created_at="2026-04-20T12:00:00Z"))
        url = "https://archive.example/record"
        note = ProposedMisleadingNote(post_id="1", note_text=f"{wording} {url}",
                                      misleading_tags=["missing_important_context"])
        claim = {"wording": wording, "evidence": [{"source": url, "location": "text", "excerpt": excerpt}]}
        self.audit = {"claim_verdict": "supported", "claim_review": {
            "verdict": "supported", "subject_match": "established", "claims": [claim],
            "central_claim": wording, "primary_source": url,
        }}
        context = {
            "author_spans": [assertion], "author_meaning": assertion, "target_kind": "other",
            "verdict": "checkable_premise", "reason": "Check the author's claim.",
        }
        check = {
            "finding": "supported", "reference": "C1.E1", "note_span": wording, "source_span": excerpt,
            "event_link": "same_context", "alignment": "matched", "relation": "direct",
            "timing": "established", "record_kind": "dated_observation", "date_basis": "none",
            "figures": "none", "reason": "Compare the cited record.", **evidence,
        }
        editor = {
            "verdict": "approve", "author_span": assertion, "central_claim": "C1", "note_span": wording,
            "effect": "refutes", "surviving_scenario": "none", "source_kind": "firsthand",
            "reader_change": wording, "reason": "The record contradicts the assertion.", **(judge or {}),
        }
        with patch.object(panel, "get_grok_search_json_response", side_effect=[context, {"C1": check}, editor]) as ask:
            decision = panel.review(post, note, self.audit)
        self.prompts = [call.args[0].rsplit("\n", 1)[0] for call in ask.call_args_list]
        self.assertTrue(all(call.kwargs["search"] is False for call in ask.call_args_list))
        return decision

    def test_category_does_not_contradict_a_specific_member(self):
        post = "El tren utilizado es el Roble."
        wording = "Se usó un tren de la serie Bosque, no el Roble."
        excerpt = "The trip used a train in our Forest series."
        self.assertEqual(self.review(post, wording, excerpt, alignment="compatible_labels"), "withhold")
        self.assertEqual(self.audit["reason"], "panel_evidence")
        self.assertIn("compatible_labels", self.prompts[1])
        self.assertIn("same level", self.prompts[1])
        self.assertEqual(self.review(post, wording, excerpt,
                                     judge={"surviving_scenario": "same_premise"}), "withhold")
        self.assertIn("both labels", self.prompts[2])
        self.assertEqual(self.review(post, wording,
                                     "Roble was replaced for this trip by a train from the Forest series."), "approved")

    def test_distinct_roles_can_be_corrected_with_an_explicit_record(self):
        self.assertEqual(self.review(
            "Marsh ran the research fellowship.",
            "The College ran the fellowship. Marsh funded it.",
            "The College ran the fellowship. Marsh was solely a funder.",
        ), "approved")

    def test_relative_estimate_cannot_supply_a_calendar_month(self):
        post = "The archive opened this year."
        note = "The archive opened in April 2023."
        self.assertEqual(self.review(post, note, "We opened about three years ago.",
                                     date_basis="mismatch", figures="equivalent"), "withhold")
        context, evidence = self.prompts
        self.assertIn("time precision", context)
        self.assertIn("date_basis=mismatch", evidence)
        self.assertIn("approximate relative time", evidence)
        self.assertEqual(self.audit["reason"], "panel_evidence")
        self.assertEqual(self.review(post, note, "Opening date: April 2023.",
                                     date_basis="event", figures="literal"), "approved")
        self.assertIn("another date", self.prompts[2])

    def test_list_membership_and_one_verified_counterexample_have_different_scope(self):
        post = "None of the entries won an award."
        self.assertEqual(self.review(post, "Every entry won an award.", "Entries: North and South.",
                                     finding="scope_mismatch"), "withhold")
        context, evidence = self.prompts
        self.assertIn("quantifiers", context)
        self.assertIn("each item", evidence)
        self.assertIn("full set", evidence)
        self.assertEqual(self.audit["reason"], "panel_evidence")
        self.assertEqual(self.review(post, "North won an award.", "North won the jury award."), "approved")
        self.assertIn("one counterexample", self.prompts[2])
        self.assertEqual(self.review(post, "Every entry won an award.",
                                     "The jury awarded a prize to every entry."), "approved")

    def test_repost_caption_cannot_resolve_identity_but_can_document_prior_circulation(self):
        post = "That is me in this picture."
        note = "The picture shows someone other than the author."
        caption = "Reposted from the gallery: Alex at the exhibition."
        self.assertEqual(self.review(post, note, caption, alignment="unresolved"), "withhold")
        context, evidence = self.prompts
        self.assertIn("Sharing media", context)
        self.assertIn("repost", evidence)
        self.assertIn("alignment=unresolved", evidence)
        self.assertEqual(self.audit["reason"], "panel_evidence")
        self.assertEqual(self.review(post, note, caption, judge={"source_kind": "unresolved"}), "withhold")
        self.assertIn("source_kind=unresolved", self.prompts[2])
        self.assertEqual(self.audit["reason"], "panel_source_unresolved")
        self.assertEqual(self.review("This is the first publication of this photo.",
                                     "The gallery posted this photo in 2021.", "Gallery repost of this photo, 2021.",
                                     date_basis="reporting", figures="literal"), "approved")
