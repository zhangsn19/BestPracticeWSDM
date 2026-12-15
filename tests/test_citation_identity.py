from unittest import TestCase
from unittest.mock import patch

from note_writer.citation_identity import longer_pages, resolve_sources
from note_writer.write_note import draft_from_sources


SHORT = "https://records.example.org/filing-2"
FULL = SHORT + "025/annual"
QUOTE = "Sales increased by 8% in the final quarter."
SOURCE = {"url": SHORT, "support": QUOTE}


class CitationIdentityTests(TestCase):
    def test_never_guess_suffix_or_change_query_or_sibling(self):
        for url in (SHORT, SHORT + "5", SHORT + "/annual", SHORT + "-extra/report",
                    SHORT + ".pdf", FULL + "?lang=en", FULL + "#section",
                    FULL.replace("records.", "other."), FULL.replace("https:", "http:"),
                    FULL + "/../next", FULL + " invalid"):
            self.assertEqual(longer_pages(SHORT, [url]), [])
        self.assertEqual(longer_pages(SHORT, [FULL, FULL]), [FULL])
        self.assertEqual(longer_pages("https://records.example.org", [FULL]), [])

    @patch("note_writer.citation_identity.page_capture")
    def test_normal_links_do_not_trigger_extra_calls(self, capture):
        for opened, previous in (([], []), ([SHORT, FULL], []), ([SHORT], [SHORT])):
            self.assertEqual(resolve_sources([SOURCE], opened, previous, "post", None, []), [SOURCE])
        capture.assert_not_called()

    @patch("note_writer.citation_identity.page_capture")
    def test_preserve_distinct_readable_short_page(self, capture):
        capture.return_value = {"passages": ["Separate page"]}
        self.assertEqual(resolve_sources([SOURCE], [SHORT], [FULL], "post", None, []), [SOURCE])
        capture.assert_called_once_with(SHORT, "post", None)

    @patch("note_writer.citation_identity.page_capture")
    def test_abstain_on_ambiguous_or_unsubstantiated_alternatives(self, capture):
        for prior, result, reason in (([FULL, SHORT + "024/Q1"], None, "ambiguous"),
                                      ([FULL], None, "unconfirmed"),
                                      ([FULL], {"passages": ["Sales fell."]}, "unconfirmed")):
            trace = []
            capture.side_effect = [None, result]
            self.assertIsNone(resolve_sources([SOURCE], [], prior, "post", None, trace))
            self.assertEqual(trace[0]["action"], reason)
            self.assertNotIn(FULL, str(trace))

    @patch("note_writer.citation_identity.page_capture")
    @patch("note_writer.write_note.get_grok_search_json_response")
    def test_repair_before_composition_and_only_with_literal_passage(self, ask, capture):
        def research(prompt, schema, **opts):
            if opts.get("search") is False:
                self.assertIn(FULL, prompt)
                return dict(decision="WRITE NOTE", note_text=QUOTE, source_ids=["1"])
            self.assertNotIn(FULL, prompt)
            opts["page_actions"].append(FULL)
            return dict(decision="WRITE NOTE", post_claim="Sales fell", material_difference="Growth",
                        sources=[SOURCE])
        ask.side_effect = research
        capture.side_effect = [None, {"passages": ["Report. " + QUOTE.replace("8%", "8%\n")]}]
        trace = []
        result = draft_from_sources("original", (), citation_trace=trace)
        self.assertEqual(result["note_text"], QUOTE + " " + FULL)
        self.assertEqual(trace[0]["action"], "restored_and_rechecked")
        self.assertEqual(SOURCE["url"], SHORT)
        capture.assert_called_with(FULL, "original", None)
        self.assertEqual(ask.call_count, 2)
