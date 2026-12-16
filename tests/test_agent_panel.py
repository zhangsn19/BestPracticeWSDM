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
        self.context = dict(verdict="potentially_misleading", author_meaning="Unconditional eligibility", target_kind="standing_rule",
                            reason="The venue lists a restriction.")
        self.coverage = {"C1": dict(finding="supported", reference="C1.E1", reason="The rule applies here.",
                                    relation="qualification", record_kind="standing_rule", timing="established", note_span=self.claim["wording"])}
        self.judge = dict(verdict="approve", central_claim="C1", reader_change="Residents also need a pass.",
                          effect="qualifies", surviving_scenario="none", note_span=self.claim["wording"],
                          reason="Visitors learn what they must bring.")
        self.ask = self.enterContext(patch.object(panel, "get_grok_search_json_response"))

    def run_panel(self, *responses):
        self.ask.reset_mock()
        self.ask.side_effect = responses
        return panel.review(self.post, self.note, self.audit, model="mock-model")

    def test_three_requests_blind_context_independent_coverage_and_exact_judgment(self):
        self.assertEqual(self.run_panel(self.context, self.coverage, self.judge), "approved")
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
        claims = {"C1": {"wording": self.claim["wording"], "evidence": {"C1.E1": self.claim["evidence"][0]}}}
        self.assertEqual(challenge, {"original": original, "note": self.note.note_text, "claims": claims})
        self.assertEqual(decision, dict(challenge, context=self.context, coverage=self.coverage, decisive_claims=["C1"]))
        self.assertEqual(self.audit["agent_panel"], {
            "decisive_claims": ["C1"], "context": self.context, "evidence": self.coverage, "judge": self.judge, "decision": "approved",
            "draft_hash": sha256(self.note.note_text.encode()).hexdigest(),
        })

    def test_clear_interpretation_or_evidence_veto_cannot_be_overridden(self):
        for role, verdict, count in (
            ("context", "accurate_in_context", 1), ("context", "no_factual_assertion", 1),
            ("context", "unresolved", 1), ("evidence", "scope_mismatch", 2),
            ("evidence", "unsupported", 2), ("evidence", "unresolved", 2),
            ("judge", "withhold", 3), ("judge", "unresolved", 3),
        ):
            with self.subTest(role=role, verdict=verdict):
                votes = [self.context, self.coverage, self.judge]
                votes[count - 1] = ({"C1": dict(self.coverage["C1"], finding=verdict)} if role == "evidence"
                                    else dict(votes[count - 1], verdict=verdict))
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
            self.assertNotIn("central_claim", schema["properties"])
            barrier.wait()
            return self.context if schema is panel.CONTEXT else {"C1": dict(self.coverage["C1"], finding="unsupported")}

        self.ask.side_effect = vote
        self.assertEqual(panel.review(self.post, self.note, self.audit, parallel=True), "withhold")
        self.assertEqual(self.audit["reason"], "panel_evidence")
        self.assertEqual(self.ask.call_count, 2)

    def test_parallel_handoff_requires_both_reports_and_uses_exact_reference_options(self):
        def respond(prompt, schema, **kwargs):
            data = json.loads(prompt.split("\n")[-1])
            if schema is panel.CONTEXT:
                self.assertNotIn("note", data)
                return self.context
            if "central_claim" in schema["properties"]:
                self.assertEqual(data["context"], self.context)
                self.assertEqual(data["coverage"], self.coverage)
                self.assertEqual(schema["properties"]["central_claim"]["enum"], ["C1", "none"])
                return self.judge
            self.assertNotIn("context", data)
            self.assertEqual(schema["properties"]["C1"]["properties"]["reference"]["enum"], ["C1.E1", "none"])
            return self.coverage

        self.ask.side_effect = respond
        self.assertEqual(panel.review(self.post, self.note, self.audit, parallel=True), "approved")
        self.assertEqual(self.ask.call_count, 3)

    def test_explicit_veto_without_a_quote_is_final(self):
        coverage = {"C1": dict(self.coverage["C1"], finding="unsupported", reference="none", reason="No statement about entry.")}
        self.assertEqual(self.run_panel(self.context, coverage, self.judge), "withhold")
        self.assertEqual(self.ask.call_count, 2)

    def test_two_claims_cannot_share_an_unrelated_reference_or_skip_a_gap(self):
        self.audit["claim_review"]["claims"].append({"wording": "The pass costs $5.", "evidence": [
            {"source": "https://venue.example/rules", "location": "passage 2", "excerpt": "Passes cost $5."}]})
        self.note.note_text = "Entry requires a pass. The pass costs $5. https://venue.example/rules"
        complete = dict(self.coverage, C2=dict(self.coverage["C1"], reference="C2.E1", reason="Exact price.",
                                                relation="background", note_span="The pass costs $5."))
        self.assertEqual(self.run_panel(self.context, complete, self.judge), "approved")
        self.assertEqual(self.run_panel(self.context, complete, dict(
            self.judge, central_claim="C2", note_span="The pass costs $5.")), "withhold")
        self.assertEqual(self.audit["reason"], "panel_indirect_claim")
        for bad in (self.coverage, dict(complete, C2=self.coverage["C1"]),
                    dict(complete, C2=dict(complete["C2"], reference="none"))):
            self.assertEqual(self.run_panel(self.context, bad, self.judge), "retry")
            self.assertEqual(self.ask.call_count, 2)
        gap = dict(complete, C2=dict(complete["C2"], finding="scope_mismatch"))
        self.assertEqual(self.run_panel(self.context, gap, self.judge), "withhold")
        self.assertEqual(self.audit["agent_panel"]["failed_claims"], ["C2"])
        self.assertEqual(self.ask.call_count, 2)

    def test_agreeing_reviewers_cannot_substitute_another_clause_or_drop_a_limit(self):
        for post, correction, background, fragment in [
            ("Entry is free.", "Entry is free only on Sundays.", "Tours start at noon.", "Entry is free"),
            ("全线停运。", "仅北段停运。", "全线共十站。", "停运"),
        ]:
            with self.subTest(post=post):
                self.post.post.text = post
                self.context["author_meaning"] = post
                self.note.note_text = f"{correction} {background} https://venue.example/rules"
                self.audit["claim_review"]["claims"] = [
                    dict(wording=text, evidence=[dict(source="https://venue.example/rules",
                                                      location="rules", excerpt=text)])
                    for text in (correction, background)
                ]
                report = dict(self.coverage, C2=dict(self.coverage["C1"], reference="C2.E1",
                                                     relation="background", note_span=background))
                for quoted in (background, fragment, correction):
                    report["C1"] = dict(self.coverage["C1"], note_span=quoted)
                    result = self.run_panel(self.context, report, dict(self.judge, note_span=quoted))
                    self.assertEqual(result, "approved" if quoted == correction else "withhold")

    def test_true_history_cannot_resolve_a_new_event(self):
        self.post.post.text = "The performer died yesterday."
        self.note.note_text = "Born in 1958. Active since 1979. https://example.org/profile"
        self.context["target_kind"] = "event"
        self.context["author_meaning"] = "The performer died yesterday."
        self.audit["claim_review"]["claims"] = [
            dict(wording=wording, evidence=[dict(source="https://example.org/profile",
                                                location="profile", excerpt=excerpt)])
            for wording, excerpt in [("Born in 1958.", "Born 1958"), ("Active since 1979.", "1979–present")]
        ]
        coverage = {
            "C1": dict(self.coverage["C1"], relation="background", timing="time_independent",
                       note_span="Born in 1958.", reason="Birth year only."),
            "C2": dict(self.coverage["C1"], reference="C2.E1", relation="proxy", timing="gap",
                       note_span="Active since 1979.", reason="Undated range could be stale."),
        }
        for relation, expected in [("proxy", "panel_no_correction"), ("direct", "panel_time_gap")]:
            coverage["C2"]["relation"] = relation
            self.assertEqual(self.run_panel(self.context, coverage, self.judge), "withhold")
            self.assertEqual(self.ask.call_count, 2)
            self.assertEqual(self.audit["reason"], expected)

        # Even a confident misclassification cannot turn an undated range into an event.
        coverage["C2"].update(record_kind="dated_observation", timing="established")
        self.assertEqual(self.run_panel(self.context, coverage, self.judge), "withhold")
        self.assertEqual(self.audit["reason"], "panel_time_gap")

    def test_event_with_direct_source_can_pass(self):
        self.post.post.text = "The venue cancelled the show."
        self.context.update(target_kind="event", author_meaning="The show was cancelled.")
        self.note.note_text = "The show went ahead. https://venue.example/archive"
        self.claim.update(wording="The show went ahead.")
        self.claim["evidence"][0].update(excerpt="The show went ahead.", source="https://venue.example/archive")
        self.coverage["C1"].update(record_kind="event_record", relation="direct", note_span=self.claim["wording"])
        self.judge.update(effect="refutes", note_span=self.claim["wording"], reader_change="It took place.")
        self.assertEqual(self.run_panel(self.context, self.coverage, self.judge), "approved")

    def test_approval_cannot_add_missing_conclusions_or_ignore_a_surviving_premise(self):
        for changes, expected in [
            ({"note_span": "The venue is closed."}, "panel_missing_span"),
            ({"note_span": "https://venue.example/rules"}, "panel_missing_span"),
            ({"effect": "unchanged"}, "panel_unresolved_premise"),
            ({"surviving_scenario": "Every resident is automatically issued a pass."}, "panel_unresolved_premise"),
        ]:
            with self.subTest(changes=changes):
                self.assertEqual(self.run_panel(self.context, self.coverage, dict(self.judge, **changes)), "withhold")
                self.assertEqual(self.audit["reason"], expected)

    def test_synthesis_needs_a_known_correction_and_reader_change(self):
        for change in ({"central_claim": "C9"}, {"reader_change": " "}):
            self.assertEqual(self.run_panel(self.context, self.coverage, dict(self.judge, **change)), "retry")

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
                self.assertEqual(self.run_panel(self.context, self.coverage, bad), "retry")
                self.assertEqual(self.audit["reason"], "panel_judge_error")
                self.assertNotIn("SECRET_INPUT", str(self.audit))
                self.assertNotIn("judge", self.audit["agent_panel"])
                self.assertEqual(self.audit["agent_panel"]["evidence"], self.coverage)
