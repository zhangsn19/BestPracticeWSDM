import json
from datetime import UTC, datetime
from hashlib import sha256
from threading import Barrier, Event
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
        self.context = {"verdict": "potentially_misleading", "author_meaning": "Unconditional eligibility",
                        "author_spans": ["All residents can enter."],
                        "target_kind": "standing_rule", "reason": "The venue lists a restriction."}
        self.coverage = {"C1": {
            "event_link": "same_context",
            "finding": "supported", "reference": "C1.E1", "reason": "The rule applies here.",
            "relation": "qualification", "record_kind": "standing_rule", "timing": "established",
            "note_span": self.claim["wording"], "source_span": "Only pass holders may enter.",
            "alignment": "matched", "date_basis": "none", "figures": "none",
        }}
        self.judge = {"verdict": "approve", "central_claim": "C1", "reader_change": "Residents also need a pass.",
                      "author_span": "All residents can enter.",
                      "source_kind": "firsthand",
                      "effect": "qualifies", "surviving_scenario": "none", "note_span": self.claim["wording"],
                      "reason": "Visitors learn what they must bring."}
        self.ask = self.enterContext(patch.object(panel, "get_grok_search_json_response"))

    def run_panel(self, *responses):
        self.ask.reset_mock()
        self.ask.side_effect = responses
        return panel.review(self.post, self.note, self.audit, model="mock-model")

    def test_three_requests_blind_context_independent_coverage_and_exact_judgment(self):
        self.assertEqual(self.run_panel(self.context, self.coverage, self.judge), "approved")
        self.assertEqual(self.ask.call_count, 3)
        requests = self.ask.call_args_list
        self.assertEqual([r.kwargs["search"] for r in requests], [False, False, False])
        for i, r in enumerate(requests):
            self.assertEqual(r.kwargs["model_override"], "mock-model")
            if i:
                self.assertIn("preview frame", r.kwargs["images"][0][0])
            else:
                self.assertFalse(r.kwargs["images"])
            for hidden in ("PRIVATE_SCORE", "WRITER_HINT", "READER_INPUT", "reader.example"):
                self.assertNotIn(hidden, r.args[0])
        original, challenge, decision = [json.loads(r.args[0].split("\n")[-1]) for r in requests]
        self.assertEqual(original, {"post": challenge["original"]["post"]})
        self.assertEqual(set(challenge["original"]), {"post", "quoted_post", "in_reply_to_post"})
        self.assertNotIn(self.claim["wording"], requests[0].args[0])
        self.assertNotIn("venue.example", requests[0].args[0])
        claims = {"C1": {"wording": self.claim["wording"], "evidence": {"C1.E1": self.claim["evidence"][0]}}}
        self.assertEqual(challenge["note"], self.note.note_text)
        self.assertEqual(challenge["claims"], claims)
        self.assertEqual(decision, dict(challenge, context=self.context, coverage=self.coverage, decisive_claims=["C1"]))
        self.assertEqual(self.audit["agent_panel"], {
            "decisive_claims": ["C1"], "context": self.context, "evidence": self.coverage, "judge": self.judge, "decision": "approved",
            "draft_hash": sha256(self.note.note_text.encode()).hexdigest(),
        })

    def test_reaction_cannot_inherit_an_assertion_from_a_quote_or_reply(self):
        self.post.post.text = "What a disgrace. https://t.co/123"
        for other in (self.post.quoted_post, self.post.in_reply_to_post):
            other.text = "All residents can enter."
            with self.subTest(other=other.post_id):
                self.assertEqual(self.run_panel(self.context, self.coverage, self.judge), "withhold")
                self.assertEqual(self.audit["reason"], "panel_author_span")
                self.assertNotIn("judge", self.audit["agent_panel"])

    def test_author_reader_cannot_select_a_url_or_invent_a_claim(self):
        self.post.post.text = "Agreed! https://t.co/abc"
        for spans in ([], ["https://t.co/abc"], ["Agreed!", "Anyone can enter."]):
            with self.subTest(spans=spans):
                self.assertEqual(self.run_panel(dict(self.context, author_spans=spans),
                                               self.coverage, self.judge), "withhold")
                self.assertEqual(self.audit["reason"], "panel_author_span")

    def test_only_one_of_multiple_author_assertions_needs_correction(self):
        self.post.post.text = "The museum reopened. All residents can enter. How nice!"
        context = dict(self.context, author_spans=["The museum reopened.", "All residents can enter."])
        self.assertEqual(self.run_panel(context, self.coverage, self.judge), "approved")
        for target in ("How nice!", "Entrance update.", "residents"):
            with self.subTest(target=target):
                self.assertEqual(self.run_panel(context, self.coverage, dict(self.judge, author_span=target)), "withhold")
                self.assertEqual(self.audit["reason"], "panel_target_mismatch")

    def test_prior_incident_involving_one_participant_cannot_supply_the_other_identity(self):
        self.post.post.text = "The passenger from the train incident was released."
        self.context.update(author_spans=[self.post.post.text], author_meaning=self.post.post.text, target_kind="event")
        wording = "The defendant had threatened a student at a school two years earlier."
        self.note.note_text = wording + " https://venue.example/rules"
        self.claim.update(wording=wording)
        self.claim["evidence"][0]["excerpt"] = wording
        self.coverage["C1"].update(relation="direct", record_kind="event_record", note_span=wording,
                                    source_span=wording, event_link="unlinked")
        self.judge.update(author_span=self.post.post.text, note_span=wording)
        self.assertEqual(self.run_panel(self.context, self.coverage, self.judge), "withhold")
        self.assertEqual(self.audit["agent_panel"]["failed_claims"], ["C1"])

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

    def test_clear_premise_can_be_checked_by_evidence_agent_without_a_second_search(self):
        reader = dict(self.context, verdict="checkable_premise")
        self.assertEqual(self.run_panel(reader, self.coverage, self.judge), "approved")
        self.assertFalse(self.ask.call_args_list[0].kwargs["search"])
        self.assertEqual(self.run_panel(reader, self.coverage, dict(self.judge, verdict="withhold")), "withhold")
        self.assertEqual(self.run_panel(dict(reader, author_meaning=""), self.coverage, self.judge), "retry")

    def test_parallel_reviewers_keep_independent_vetoes(self):
        barrier = Barrier(2, timeout=3)

        def vote(prompt, schema, **kwargs):
            self.assertNotIn("central_claim", schema["properties"])
            barrier.wait()
            return self.context if schema is panel.CONTEXT else {"C1": dict(self.coverage["C1"], finding="unsupported")}

        self.ask.side_effect = vote
        self.assertEqual(panel.review(self.post, self.note, self.audit, parallel=True), "withhold")
        self.assertEqual(self.audit["reason"], "panel_evidence")
        self.assertEqual(self.ask.call_count, 2)

    def test_parallel_veto_does_not_wait_for_a_stalled_peer(self):
        for veto in ("context", "evidence"):
            with self.subTest(veto=veto):
                barrier = Barrier(2, timeout=3)
                released, finished = Event(), Event()

                def respond(prompt, schema, *, barrier=barrier, veto=veto, released=released, finished=finished, **kwargs):
                    barrier.wait()
                    if schema is panel.CONTEXT and veto == "context":
                        return dict(self.context, verdict="accurate_in_context")
                    if schema is not panel.CONTEXT and veto == "evidence":
                        return {"C1": dict(self.coverage["C1"], finding="scope_mismatch")}
                    released.wait(1)
                    finished.set()
                    return self.context if schema is panel.CONTEXT else self.coverage

                self.ask.side_effect = respond
                try:
                    self.assertEqual(panel.review(self.post, self.note, self.audit, parallel=True), "withhold")
                    self.assertEqual(self.audit["reason"], "panel_" + veto)
                    self.assertFalse(finished.is_set())
                finally:
                    released.set()
                    self.assertTrue(finished.wait(3))
                self.assertNotIn("judge", self.audit["agent_panel"])

    def test_parallel_transport_failure_cannot_erase_an_explicit_veto(self):
        def respond(prompt, schema, **kwargs):
            if schema is panel.CONTEXT:
                raise TimeoutError("SECRET_INPUT")
            return {"C1": dict(self.coverage["C1"], finding="unsupported")}

        self.ask.side_effect = respond
        self.assertEqual(panel.review(self.post, self.note, self.audit, parallel=True), "withhold")
        self.assertEqual(self.audit["reason"], "panel_evidence")
        self.assertNotIn("SECRET_INPUT", str(self.audit))

    def test_review_deadline_excludes_late_approvals_without_losing_completed_reports(self):
        for stalled in ("context", "evidence", "judge"):
            released, finished = Event(), Event()

            def respond(prompt, schema, *, stalled=stalled, released=released, finished=finished, **kwargs):
                role = ("context" if schema is panel.CONTEXT else
                        "judge" if "central_claim" in schema["properties"] else "evidence")
                if role == stalled:
                    released.wait(1)
                    finished.set()
                return {"context": self.context, "evidence": self.coverage, "judge": self.judge}[role]

            self.ask.side_effect = respond
            with self.subTest(stalled=stalled):
                try:
                    self.assertEqual(panel.review(self.post, self.note, self.audit, parallel=True, timeout=.1), "retry")
                    self.assertEqual(self.audit["reason"], f"panel_{stalled}_error")
                    self.assertEqual(self.audit["agent_panel"]["error"], "TimeoutError")
                    self.assertFalse(finished.is_set())
                finally:
                    released.set()
                    self.assertTrue(finished.wait(3))
                report = self.audit["agent_panel"]
                self.assertNotIn("judge", report)
                self.assertIn("evidence" if stalled == "context" else "context", report)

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
                                                alignment="matched", date_basis="none", figures="literal",
                                                source_span="Passes cost $5.",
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
        swapped = dict(complete, C2=dict(complete["C2"], note_span="Entry requires a pass."))
        self.assertEqual(self.run_panel(self.context, swapped, self.judge), "withhold")
        self.assertEqual(self.audit["agent_panel"]["failed_claims"], ["C2"])

    def test_agreeing_reviewers_cannot_substitute_another_clause_or_drop_a_limit(self):
        for post, correction, background, fragment in [
            ("Entry is free.", "Entry is free only on Sundays.", "Tours start at noon.", "Entry is free"),
            ("全线停运。", "仅北段停运。", "全线共十站。", "停运"),
        ]:
            with self.subTest(post=post):
                self.post.post.text = post
                self.context["author_spans"] = [post]
                self.judge["author_span"] = post
                self.context["author_meaning"] = post
                self.note.note_text = f"{correction} {background} https://venue.example/rules"
                self.audit["claim_review"]["claims"] = [
                    {"wording": text, "evidence": [{"source": "https://venue.example/rules",
                                                    "location": "rules", "excerpt": text}]}
                    for text in (correction, background)
                ]
                report = dict(self.coverage, C2=dict(self.coverage["C1"], reference="C2.E1",
                                                     relation="background", note_span=background, source_span=background))
                for quoted in (background, fragment, correction):
                    report["C1"] = dict(self.coverage["C1"], note_span=quoted, source_span=correction)
                    result = self.run_panel(self.context, report, dict(self.judge, note_span=quoted))
                    self.assertEqual(result, "approved" if quoted == correction else "withhold")

    def test_true_history_cannot_resolve_a_new_event(self):
        self.post.post.text = "The performer died yesterday."
        self.context["author_spans"] = [self.post.post.text]
        self.note.note_text = "Born in 1958. Active since 1979. https://example.org/profile"
        self.context["target_kind"] = "event"
        self.context["author_meaning"] = "The performer died yesterday."
        self.audit["claim_review"]["claims"] = [
            {"wording": wording, "evidence": [{"source": "https://example.org/profile",
                                               "location": "profile", "excerpt": excerpt}]}
            for wording, excerpt in [("Born in 1958.", "Born 1958"), ("Active since 1979.", "1979–present")]
        ]
        coverage = {
            "C1": dict(self.coverage["C1"], relation="background", timing="time_independent",
                       alignment="matched", date_basis="event", figures="literal", source_span="Born 1958",
                       note_span="Born in 1958.", reason="Birth year only."),
            "C2": dict(self.coverage["C1"], reference="C2.E1", relation="proxy", timing="gap",
                       alignment="matched", date_basis="event", figures="literal", source_span="1979–present",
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
        self.context["author_spans"] = [self.post.post.text]
        self.judge["author_span"] = self.post.post.text
        self.context.update(target_kind="event", author_meaning="The show was cancelled.")
        self.note.note_text = "The show went ahead. https://venue.example/archive"
        self.claim.update(wording="The show went ahead.")
        self.claim["evidence"][0].update(excerpt="The show went ahead.", source="https://venue.example/archive")
        self.coverage["C1"].update(record_kind="event_record", relation="direct",
                                   note_span=self.claim["wording"], source_span="The show went ahead.")
        self.judge.update(effect="refutes", note_span=self.claim["wording"], reader_change="It took place.")
        self.assertEqual(self.run_panel(self.context, self.coverage, self.judge), "approved")
        self.coverage["C1"]["alignment"] = "wrong_stage"
        self.assertEqual(self.run_panel(self.context, self.coverage, self.judge), "withhold")

    def dated_vote(self):
        self.post.post.text = "North approved the proposal before the hearing."
        self.context["author_spans"] = [self.post.post.text]
        self.judge["author_span"] = self.post.post.text
        wording = "On 12 April, North approved it by 8 votes."
        excerpt = "Published 17 April. North held a hearing on 10 April. On 12 April, North approved it by 8 votes."
        self.claim.update(wording=wording)
        self.claim["evidence"][0].update(excerpt=excerpt)
        self.note.note_text = wording + " https://venue.example/rules"
        self.context.update(target_kind="event", author_meaning=self.post.post.text)
        self.coverage["C1"].update(
            record_kind="event_record", relation="direct", note_span=wording, reason="Vote after hearing.",
            alignment="matched", date_basis="event", figures="literal", source_span=wording,
        )
        self.judge.update(effect="refutes", note_span=wording, reader_change="Approval followed the hearing.")

    def test_dates_and_figures_are_bound_to_the_selected_event_not_another_sentence(self):
        self.dated_vote()
        self.assertEqual(self.run_panel(self.context, self.coverage, self.judge), "approved")
        for find, replace in (("12 April", "17 April"), ("12 April", "10 April"),
                              ("8 votes", "18 votes"), ("8 votes", "8% of votes")):
            with self.subTest(replacement=replace):
                self.dated_vote()
                self.note.note_text = self.note.note_text.replace(find, replace)
                wording = self.claim["wording"] = self.claim["wording"].replace(find, replace)
                self.judge["note_span"] = self.coverage["C1"]["note_span"] = wording
                self.assertEqual(self.run_panel(self.context, self.coverage, self.judge), "withhold")
                self.assertEqual(self.audit["agent_panel"]["failed_claims"], ["C1"])
                self.assertNotIn("judge", self.audit["agent_panel"])

    def test_post_timestamp_alone_cannot_document_a_disputed_event(self):
        self.dated_vote()
        wording = self.claim["wording"] = "The vote took place on 12 April."
        self.note.note_text = wording + " https://venue.example/rules"
        self.claim["evidence"][0].update(location="posted_utc", excerpt="12 April")
        self.coverage["C1"].update(note_span=wording, source_span="12 April", record_kind="dated_observation")
        self.judge["note_span"] = wording
        self.assertEqual(self.run_panel(self.context, self.coverage, self.judge), "withhold")
        self.assertNotIn("judge", self.audit["agent_panel"])

    def test_supported_claim_with_missing_source_span_is_a_retryable_incomplete_report(self):
        self.coverage["C1"]["source_span"] = " "
        self.assertEqual(self.run_panel(self.context, self.coverage, self.judge), "retry")
        self.assertEqual(self.audit["reason"], "panel_evidence_error")

    def test_agreement_on_support_cannot_override_a_specific_scope_conflict(self):
        self.dated_vote()
        for changes in ({"alignment": "different_subject"}, {"alignment": "different_event"},
                        {"alignment": "wrong_stage"}, {"date_basis": "publication_only"},
                        {"date_basis": "unresolved"}, {"figures": "mismatch"}, {"figures": "none"},
                        {"source_span": "On 12 April, South approved it by 8 votes."}):
            with self.subTest(changes=changes):
                coverage = {"C1": dict(self.coverage["C1"], **changes)}
                self.assertEqual(self.run_panel(self.context, coverage, self.judge), "withhold")
                self.assertEqual(self.audit["reason"], "panel_evidence")
                self.assertNotIn("judge", self.audit["agent_panel"])

    def test_literal_numerals_cannot_trade_places_or_count_twice(self):
        for quote in ("On 8 April, North approved it by 12 votes.", "On 12 April, North approved it unanimously."):
            with self.subTest(quote=quote):
                self.dated_vote()
                if "unanimously" in quote:
                    self.note.note_text = self.note.note_text.replace("8 votes", "12 votes")
                    self.claim["wording"] = self.claim["wording"].replace("8 votes", "12 votes")
                    self.coverage["C1"]["note_span"] = self.judge["note_span"] = self.claim["wording"]
                self.claim["evidence"][0]["excerpt"] = self.coverage["C1"]["source_span"] = quote
                self.assertEqual(self.run_panel(self.context, self.coverage, self.judge), "withhold")

    def test_action_count_does_not_establish_number_of_successes(self):
        for count in ("three", "7"):
            self.dated_vote()
            text = f"Their {count} attempts succeeded."
            excerpt = f"They made {count} attempts and succeeded."
            self.note.note_text = text + " https://venue.example/rules"
            self.claim["wording"] = self.judge["note_span"] = text
            self.claim["evidence"][0]["excerpt"] = excerpt
            report = self.coverage["C1"]
            report.update(note_span=text, source_span=excerpt, date_basis="none")
            self.assertEqual(self.run_panel(self.context, self.coverage, self.judge), "withhold")
            self.claim["evidence"][0]["excerpt"] = report["source_span"] = text
            self.assertEqual(self.run_panel(self.context, self.coverage, self.judge), "approved")

    def test_primary_review_requires_the_decisive_reference_to_be_the_verified_primary_body(self):
        self.dated_vote()
        source = self.claim["evidence"][0]
        self.audit["claim_review"].update(primary_source=source["source"], central_claim=self.claim["wording"])
        self.claim["evidence"].append(dict(source, source="https://paper.example/coverage"))
        self.note.note_text += " https://paper.example/coverage"
        self.assertEqual(self.run_panel(self.context, self.coverage, self.judge), "approved")
        self.assertNotIn("primary_source", self.ask.call_args_list[1].args[0])
        for other in (dict(source, location="posted_utc"), self.claim["evidence"][1]):
            with self.subTest(other=other):
                self.claim["evidence"][1] = other
                self.coverage["C1"]["reference"] = "C1.E2"
                self.assertEqual(self.run_panel(self.context, self.coverage, self.judge), "withhold")
                self.assertEqual(self.audit["reason"], "panel_primary_mismatch")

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

    def test_a_separate_condition_is_not_a_counterexample_to_its_necessity(self):
        extra = dict(self.judge, surviving_scenario="only_with_added_condition",
                     reason="Residents who separately obtain the pass can still enter.")
        self.assertEqual(self.run_panel(self.context, self.coverage, extra), "approved")
        self.assertEqual(self.run_panel(self.context, self.coverage, dict(extra, effect="refutes")), "withhold")
        for case in ("same_premise", "uncertain"):
            self.assertEqual(self.run_panel(self.context, self.coverage,
                                            dict(extra, surviving_scenario=case)), "withhold")
        self.coverage["C1"]["relation"] = "direct"
        self.assertEqual(self.run_panel(self.context, self.coverage, extra), "withhold")
        # A directly documented condition can still qualify the implied entitlement.
        self.audit["impact"] = "qualification"
        self.assertEqual(self.run_panel(self.context, self.coverage, extra), "approved")
        self.audit["impact"] = "background"
        self.assertEqual(self.run_panel(self.context, self.coverage, extra), "withhold")

    def test_synthesis_requires_explicitly_grounded_source(self):
        for kind, expected in (("firsthand", "approved"), ("attributed_report", "approved"),
                               ("unresolved", "withhold")):
            self.assertEqual(self.run_panel(self.context, self.coverage, dict(self.judge, source_kind=kind)),
                             expected)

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
