from unittest import TestCase
from unittest.mock import patch

import requests

from note_writer.write_note import find_research_leads
from validate_query_support import contrast, reference_notes
from validate_web_queries import compare, summarize


class WebQueryTests(TestCase):
    def test_trace_requires_the_returned_source_to_be_opened_in_the_same_lookup(self):
        matched = "https://example.org/report"
        other = "https://example.org/calendar"
        responses = iter(
            [
                ({"queries": ["a", "b"]}, []),
                (
                    {"url": matched + "#table", "finding": "First record"},
                    [matched + "#intro", other],
                ),
                ({"url": other, "finding": "Next record"}, [matched]),
            ]
        )

        def answer(*args, page_actions=None, **kwargs):
            result, actions = next(responses)
            if page_actions is not None:
                page_actions.extend(actions)
            return result

        opened, counts = set(), {}
        with patch(
            "note_writer.write_note.get_grok_search_json_response", side_effect=answer
        ):
            leads = find_research_leads(
                "post", "recipe", query_counts=counts, opened_leads=opened
            )
        self.assertEqual(len(leads), 2)
        self.assertEqual(opened, {matched})
        self.assertEqual(
            counts, {"planned": 2, "completed": 2, "returned_urls_with_page_action": 1}
        )

    def test_queries_preserve_an_independent_success_and_retry_unresolved_transport(
        self,
    ):
        failure = requests.ConnectionError("interrupted")
        record = {"url": "https://example.org/record", "finding": "Evidence"}
        empty = {"url": "", "finding": ""}
        for outcomes in (
            [failure, record],
            [record, failure],
            [failure, empty],
            [failure, failure],
        ):
            counts = {}
            with (
                self.subTest(outcomes=outcomes),
                patch(
                    "note_writer.write_note.get_grok_search_json_response",
                    side_effect=[{"queries": ["a", "b"]}, *outcomes],
                ) as lookup,
            ):
                if record in outcomes:
                    self.assertEqual(
                        find_research_leads("post", "method", query_counts=counts),
                        [record],
                    )
                else:
                    with self.assertRaises(requests.ConnectionError):
                        find_research_leads("post", "method", query_counts=counts)
                self.assertEqual(lookup.call_count, 3)
                self.assertEqual(counts["transport_errors"], outcomes.count(failure))
                self.assertEqual(counts["completed"], 2 - outcomes.count(failure))

    def test_hidden_reference_and_incomplete_pairs(self):
        target = "https://news.example.org/doc"
        seen = []

        def research(desc, recipe, model, *, query_counts, opened_leads):
            seen.append(desc)
            query_counts.update(planned=1, completed=1)
            if "publisher" in recipe:
                opened_leads.add(target)
                return [{"url": target + "#paragraph", "finding": "record"}]
            return []

        with (
            patch(
                "validate_web_queries.read_post",
                return_value=("available", "Claim wording " + target),
            ),
            patch("validate_web_queries.find_research_leads", side_effect=research),
        ):
            case = compare("123", {target}, "model")
        self.assertTrue(all(target not in d for d in seen))
        self.assertTrue(case["arms"]["record_terms"]["exact_with_page_action"])
        report = summarize(
            [
                case,
                {"excerpt": "unavailable", "arms": {}},
                {
                    "excerpt": "available",
                    "arms": {
                        "claim_terms": {"error": "Timeout"},
                        "record_terms": case["arms"]["record_terms"],
                    },
                },
            ]
        )
        self.assertEqual(
            (
                report["sampled_posts"],
                report["complete_pairs"],
                report["record_only_exact"],
            ),
            (3, 1, 1),
        )
        self.assertEqual(report["arms"]["claim_terms"]["errors"], 1)
        self.assertEqual(
            report["arms"]["record_terms"]["in_complete_pairs"]["exact_reference_url"],
            1,
        )

    def test_support_checks_share_identical_pages_and_preserve_empty_and_error_arms(
        self,
    ):
        url = "https://example.org/record"
        case = {
            "post_id": "1",
            "arms": {
                "claim_terms": {"returned": [url]},
                "record_terms": {"returned": []},
            },
        }
        with patch("validate_query_support.verify", side_effect=ValueError()) as verify:
            result = contrast(case, ("Correction", [url]), "model")
        verify.assert_called_once()
        self.assertEqual(result["reference"], result["claim_terms"])
        self.assertEqual(result["reference"]["verdict"], "error")
        self.assertEqual(result["record_terms"]["verdict"], "no_leads")

    def test_reference_chosen_by_time_and_published_human_outcome(self):
        pid = "123"
        at = (int(pid) >> 22) + 1288834974657

        def note(nid, delay, summary):
            return {
                "noteId": nid,
                "tweetId": pid,
                "summary": summary,
                "createdAtMillis": at + delay,
                "classification": "MISINFORMED_OR_POTENTIALLY_MISLEADING",
                "noteAuthorParticipantId": "api",
            }

        first = "First https://example.org/record"
        notes = [
            note("1", 1, first),
            note("2", 3, "Second https://example.org/two"),
            note("3", 0, first),
            note("4", 0, first + " https://example.org/other"),
        ]
        history = [
            {
                "noteId": n["noteId"],
                "firstNonNMRStatus": "NMR" if n["noteId"] == "3" else "CRH",
                "timestampMillisOfFirstNonNMRStatus": str(at + 20),
            }
            for n in reversed(notes)
        ]
        self.assertEqual(
            reference_notes([pid], notes, history, {"api"}),
            {
                pid: (
                    "First",
                    ["https://example.org/record", "https://example.org/other"],
                )
            },
        )
