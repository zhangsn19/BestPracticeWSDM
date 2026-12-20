from unittest import TestCase
from unittest.mock import patch

from note_writer.claim_scope import OpenedPages, mixed_fragment, rejection
from note_writer.write_note import _verify_note


URL = "https://example.org/report"


def check(span, kind, quote="", basis="explicit_record", source=URL):
    return dict(span=span, kind=kind, basis=basis, evidence=[dict(url=source, excerpt=quote)])


def verify(note, checks, text, *, fluent=True):
    return rejection(note + " " + URL, dict(fluent=fluent, scope_checks=checks),
                     [dict(url=URL, text=text)], OpenedPages())


class ClaimScopeTests(TestCase):
    @patch("note_writer.write_note.get_grok_search_json_response")
    def test_group_name_does_not_turn_eligibility_into_a_prevalence_claim(self, ask):
        post = "Residents get parking and pool access."
        note = "Pool access also requires a permit."
        ask.return_value = dict(
            fluent=True, supported=True, relation="direct_evidence", impact="qualification",
            claim_type="rule_or_entitlement", finding_type="rule_only",
            target_claim=post, cited_finding=note, reach_claim="Residents", reach_finding="",
            scope_checks=[check(note, "fact", note)],
        )
        def verify_post():
            return _verify_note(post, note + " " + URL, material_review={},
                                source_records=[dict(url=URL, text=note)])
        self.assertTrue(verify_post())
        ask.return_value.update(claim_type="population_or_effect")
        self.assertFalse(verify_post())
        ask.return_value.update(claim_type="rule_or_entitlement", impact="background")
        self.assertFalse(verify_post())

    @patch("note_writer.write_note.get_grok_search_json_response")
    def test_observable_actions_alone_do_not_resolve_intent(self, ask):
        note = "Eight witnesses signed the letter."
        ask.return_value = dict(
            fluent=True, supported=True, relation="direct_evidence", impact="correction",
            claim_type="motive_or_judgment", finding_type="action_only",
            target_claim="They wanted attention.", cited_finding=note,
            scope_checks=[check(note, "fact", note)],
        )
        audit = {}
        self.assertFalse(_verify_note("They wanted attention.", note + " " + URL,
                                      material_review=audit, source_records=[dict(url=URL, text=note)]))
        self.assertEqual(audit["impact"], "background")
        ask.return_value.update(target_claim="Only two people signed.", claim_type="other")
        self.assertTrue(_verify_note("Only two people signed.", note + " " + URL,
                                     material_review={}, source_records=[dict(url=URL, text=note)]))

    @patch("note_writer.write_note.get_grok_search_json_response")
    def test_later_event_is_not_a_correction_of_a_conditional_statement(self, ask):
        note = "The park reopened the following week."
        ask.return_value = dict(
            fluent=True, supported=True, relation="direct_evidence", impact="later_update_only",
            target_claim="The park may reopen next week.", cited_finding=note,
            scope_checks=[check(note, "fact", note)],
        )
        audit = {}
        self.assertFalse(_verify_note("The park may reopen next week.", note + " " + URL,
                                      material_review=audit, source_records=[dict(url=URL, text=note)]))
        self.assertEqual(audit["impact"], "later_update_only")
        self.assertEqual(audit["scope_failure"], "claim_mismatch")

    def test_typographic_quotes_and_clause_boundaries_keep_all_words(self):
        for note, spans in [
            ("The agency’s file says “pending”; nobody was denied.",
             ['The agency\'s file says "pending"', 'nobody was denied']),
            ("Sí, se aplicó un 0,5%.", ["Sí", "se aplicó un 0,5%"]),
            ("公開は昨日。収録は先月。", ["公開は昨日", "収録は先月"]),
        ]:
            with self.subTest(note=note):
                self.assertIsNone(verify(note, [check(s, "fact", note) for s in spans], note))

    def test_punctuation_tolerance_cannot_skip_or_split_claim_content(self):
        for note, spans in [
            ("She did not sign.", ["She did", "sign"]),
            ("She cannot sign.", ["She can", "not sign"]),
            ("Only some qualified.", ["some qualified"]),
            ("A. B.", ["B", "A"]),
            ("It was 1.5%.", ["It was 1", "5%"]),
            ("It was 1,000.", ["It was 1", "000"]),
            ("It was −5%.", ["It was", "5%"]),
            ("It was 5%.", ["It was 5"]),
            ("It was approved?", ["It was approved"]),
            ("It was “approved”.", ["It was approved"]),
        ]:
            with self.subTest(note=note):
                self.assertIn(verify(note, [check(s, "fact", note) for s in spans], note),
                              ("invalid_span", "incomplete_scope"))

    def test_excerpt_preserves_numbers_and_negation(self):
        text = "“A &amp; B” approved 12 件。東京 都"
        note = "The request passed."
        def match(quote):
            return verify(note, [check(note, "fact", quote)], text)
        self.assertIsNone(match('"A & B" approved 12 件。東京都'))
        self.assertEqual(match('approved 2 件。東京都'), "unmatched_excerpt")
        self.assertEqual(match('not approved 12 件。東京都'), "unmatched_excerpt")

    def test_excerpt_cannot_start_or_end_inside_a_number(self):
        note = "The rate is reported."
        for source, clipped in [
            ("Rate: 12.5%", "2.5%"), ("Rate: 12.5%", "5%"),
            ("Rate: −5%", "5%"), ("Rate: 12.5%", "Rate: 12"),
            ("Rate: 12.5%", "Rate: 12.5"), ("Count: 12,500", "500"),
        ]:
            with self.subTest(source=source, clipped=clipped):
                self.assertEqual(verify(note, [check(note, "fact", clipped)], source), "unmatched_excerpt")
        self.assertIsNone(verify(note, [check(note, "fact", "5%")], "Rate: 12.5%. Net: 5%."))

    def test_video_and_chatbot_do_not_prove_an_event_absent(self):
        text = "The race did not take place."
        self.assertEqual(verify(text, [check(text, "fact", basis="direct_observation")], ""),
                         "unsupported_inference")
        link = "https://x.com/grok/status/42"
        self.assertEqual(rejection(text + " " + link, dict(fluent=True, scope_checks=[
            check(text, "fact", text, source=link)]), [dict(url=link, text=text)], OpenedPages()),
            "chatbot_only")

    def test_foreign_fragment_stops_before_model_call(self):
        with patch("note_writer.write_note.get_grok_search_json_response") as ask:
            self.assertFalse(_verify_note("受付について", "確認は受付で行います。 stray tokenは不要です。 " + URL))
            ask.assert_not_called()
        for text in ("受付でIDを提示します。", "Open Houseの案内です。", "「open day」と記載。"):
            self.assertFalse(mixed_fragment(text, "受付について"))
        self.assertEqual(verify("Text", [check("Text", "fact", "Text")], "Text", fluent=False), "language")

    def test_supported_flag_cannot_override_missing_clause(self):
        prose = "The photo was reused. The author stayed home."
        result = dict(supported=True, fluent=True, relation="direct_evidence",
                      target_claim="Attendance", cited_finding="The photo was reused.",
                      scope_checks=[check("The photo was reused.", "attribution", "My picture")])
        audit = {}
        with patch("note_writer.write_note.get_grok_search_json_response", return_value=result) as model:
            self.assertFalse(_verify_note("Concert review", prose + " " + URL, material_review=audit,
                                          source_records=[dict(url=URL, text="My picture")]))
            model.assert_called_once()
        self.assertEqual(audit["scope_failure"], "incomplete_scope")

    def test_credit_does_not_establish_attendance(self):
        text = "I took the concert photograph."
        fact = "The photographer says she took the photo."
        inference = "The poster never attended."
        credit = check(fact, "attribution", text)
        self.assertIsNone(verify(fact, [credit], text))
        both = fact + " " + inference
        self.assertEqual(verify(both, [credit], text), "incomplete_scope")
        claim = check(inference, "personal_conduct", "I stayed home.")
        self.assertEqual(verify(both, [credit, claim], text), "unmatched_excerpt")
        self.assertEqual(verify(both, [credit, check(inference, "personal_conduct", basis="inference")],
                                text), "unsupported_inference")

    def test_edit_needs_a_source_about_this_image(self):
        note = "The logo was added digitally."
        proof = "The logo was inserted after the photograph was taken."
        visual = check(note, "media_edit", basis="direct_observation")
        explicit = check(note, "media_edit", proof)
        self.assertEqual(verify(note, [visual], "A photo without a logo."), "missing_direct_record")
        self.assertEqual(verify(note, [explicit], "Another angle shows no logo."), "unmatched_excerpt")
        self.assertIsNone(verify(note, [explicit], proof))

    def test_attribution_and_creator_complaint_need_separate_support(self):
        other = "https://example.org/creator"
        a, b = "The artist made this print.", "She reports a repost without credit."
        pages = OpenedPages()
        pages.bodies.update({URL: "My new print", other: "Shared again without a credit"})
        result = dict(fluent=True, scope_checks=[check(a, "attribution", "My new print"),
                      check(b, "attribution", "Shared again without a credit", source=other)])
        draft = f"{a} {b} {URL} {other}"
        self.assertIsNone(rejection(draft, result, [], pages))
        self.assertEqual(rejection(draft + " https://example.org/unrelated", result, [], pages), "unused_citation")
        self.assertEqual(rejection(draft.replace(other, "https://example.org/wrong"), result, [], pages),
                         "uncited_source")
