import json
from unittest import TestCase
from unittest.mock import patch

import public_rank
from data_models import Post, PostWithContext
from note_writer import claim_scope, paratera, reader_value, source_records, write_note
from peer_replay import blind_review


def post(pid, text, links=()):
    return PostWithContext(
        post=Post(
            post_id=pid,
            author_id="1",
            text=text,
            media=[],
            created_at="2026-01-01T00:00:00Z",
        ),
        suggested_source_links_with_counts=[
            {"url": link, "count": "1"} for link in links
        ],
    )


class ReaderValueTests(TestCase):
    def test_one_passage_id_cannot_substitute_for_another_source(self):
        pages = {
            "https://a.example/": "The service may start. No firm date.",
            "https://b.example/": "The service ended.",
        }
        table = paratera.indexed_passages(pages)
        evidence = {"url": "https://a.example/", "excerpt": "@p1.2"}
        result = {"supported": True, "scope_checks": [{"evidence": [evidence]}]}
        paratera.expand_passage_ids(result, table)
        self.assertEqual(evidence["excerpt"], "No firm date.")
        self.assertTrue(result["supported"])
        evidence["excerpt"] = "@p2.1"
        paratera.expand_passage_ids(result, table)
        self.assertFalse(result["supported"])

    def test_unexpected_script_is_repaired_without_penalizing_quotes(self):
        self.assertTrue(
            claim_scope.mixed_fragment("La puerдверta del museo.", "El museo")
        )
        self.assertFalse(
            claim_scope.mixed_fragment("El texto dice “puerдверta”.", "El museo")
        )
        self.assertTrue(
            claim_scope.mixed_fragment("Texto部分", "Museo", for_rewrite=True)
        )
        self.assertFalse(claim_scope.mixed_fragment("Texto部分", "Museo"))

    @patch.object(
        write_note, "get_grok_search_json_response", return_value={"supported": False}
    )
    def test_standalone_open_citations_uses_page_reader_even_without_tracing(self, ask):
        self.assertFalse(write_note._verify_note("post", "note", open_citations=True))
        self.assertEqual(ask.call_args.kwargs["page_actions"], [])

    def test_value_is_bounded_optional_and_never_replaces_support(self):
        perfect = dict.fromkeys(reader_value.WEIGHTS, 4)
        self.assertEqual(reader_value.score(perfect), 1)
        for invalid in (
            None,
            {},
            dict(perfect, gain=float("nan")),
            dict(perfect, gain=5),
            dict(perfect, gain=True),
        ):
            self.assertIsNone(reader_value.score(invalid))
        base = public_rank.combined_priority(0.8, None)
        best = public_rank.combined_priority(0.8, None, reader_score=1)
        weak = public_rank.combined_priority(0.8, None, reader_score=0)
        self.assertLess(weak, base)
        self.assertLess(base, best)
        self.assertLessEqual(best - weak, 0.05001)
        self.assertLess(
            public_rank.combined_priority(
                0.8, None, claim_verdict="unsupported", reader_score=1
            ),
            weak,
        )
        self.assertGreater(
            public_rank.evaluation_signal(-1), public_rank.evaluation_signal(-3)
        )
        self.assertGreater(
            public_rank.evaluation_signal(1) - public_rank.evaluation_signal(-1), 0.1
        )

    def test_same_criteria_blind_without_feedback(self):
        rows = [
            {
                "post": "hidden-post",
                "note": "secret",
                "text": "Draft",
                "team": "private-team",
                "status": "CRNH",
            }
        ]

        def answer(prompt, schema):
            for item in ("hidden-post", "secret", "private-team", "CRNH"):
                self.assertNotIn(item, prompt)
            self.assertIn(reader_value.RUBRIC, prompt)
            return {
                "0": {
                    "target": 4,
                    "gain": 0,
                    "scope": 4,
                    "clarity": 4,
                    "objection": "Already stated.",
                }
            }

        breakdown = {}
        scores = blind_review(
            rows, {"hidden-post": "Original"}, answer, breakdown=breakdown
        )
        self.assertEqual(scores["secret"], 65)
        self.assertEqual(breakdown["secret"]["gain"], 0)

    def test_malformed_optional_signal_neither_retries_nor_excuses_a_bad_verdict(self):
        fields = {
            "reader": reader_value.SCHEMA,
            "scope_checks": {"type": "array", "items": {"type": "string"}},
            "supported": {"type": "boolean"},
        }
        schema = {"properties": fields, "required": list(fields)}
        with patch.object(
            paratera,
            "chat",
            return_value='{"supported":true,"scope_checks":["verified"]}',
        ) as call:
            result = paratera.answer("dummy", "Review", schema, (), False, None, 5)
            self.assertTrue(result["supported"])
            self.assertNotIn("reader", result)
            call.assert_called_once()
        with (
            patch.object(
                paratera, "chat", return_value='{"supported":true,"reader":{}}'
            ),
            self.assertRaises(paratera.SchemaMismatch),
        ):
            paratera.answer("dummy", "Review", schema, (), False, None, 5)

    def test_existing_citation_can_be_rediscovered_but_must_reopen(self):
        from note_writer.claim_scope import OpenedPages

        actions = OpenedPages()
        actions.prior_urls = ("https://archive.example/record",)
        leads = json.dumps({"urls": [f"https://other.example/{i}" for i in range(6)]})
        token = paratera.fresh_research.set({"alternate": True})
        self.addCleanup(paratera.fresh_research.reset, token)
        with (
            patch.object(paratera, "chat", side_effect=['{"query":"terms"}', leads]),
            patch.object(paratera, "read_page", return_value=None) as read,
            patch.dict(paratera.os.environ, NOTE_NEWS_LOOKUP="0"),
        ):
            result = paratera.answer(
                "dummy", "post", write_note.SOURCE_RECORD_SCHEMA, (), True, actions, 10
            )
        self.assertIn(
            actions.prior_urls[0], [item.args[0] for item in read.call_args_list]
        )
        self.assertEqual(read.call_count, 6)
        self.assertEqual(result["decision"], "NOT ENOUGH EVIDENCE")
        self.assertEqual(actions, [])

    def test_previous_page_is_reopened_before_expensive_search(self):
        actions = claim_scope.OpenedPages()
        actions.prior_urls = ("https://archive.example/record",)
        stats = {"alternate": True}
        token = paratera.fresh_research.set(stats)
        self.addCleanup(paratera.fresh_research.reset, token)
        with (
            patch.dict(
                paratera.os.environ, NOTE_NEWS_LOOKUP="0", NOTE_SOURCE_FIRST="1"
            ),
            patch.object(
                paratera, "chat", return_value='{"decision":"NO NOTE NEEDED"}'
            ) as chat,
            patch.object(paratera, "read_page", return_value="Fresh page body") as read,
        ):
            result = paratera.answer(
                "dummy", "post", write_note.SOURCE_RECORD_SCHEMA, (), True, actions, 10
            )
        self.assertEqual(stats["previous_pages_reopened"], 1)
        self.assertEqual(result["decision"], "NO NOTE NEEDED")
        self.assertEqual(actions, list(actions.prior_urls))
        read.assert_called_once()
        chat.assert_called_once()
        self.assertIn("Fresh page body", chat.call_args.args[2])

    @patch.object(source_records, "x_texts")
    def test_isolated_batched_leads_and_recoverable_lookup_failure(self, lookup):
        first, second = "https://x.com/City/status/10", "https://x.com/Staff/status/20"
        posts = [
            post(
                "1",
                "First",
                [
                    first,
                    "https://x.com/Staff/status/1",
                    "https://x.com/Wrong/status/20",
                ],
            ),
            post("2", "Second", [second]),
        ]
        lookup.return_value = {
            "10": {
                "author": "city",
                "text": "Official statement",
                "posted_utc": "2026-02-01",
            },
            "20": {
                "author": "staff",
                "text": "Other statement",
                "posted_utc": "2026-02-02",
            },
        }
        counts = {}
        actual = source_records.reader_post_batch(posts, counts)
        lookup.assert_called_once_with({"10", "20"})
        self.assertEqual([r["url"] for r in actual["1"]], [first])
        self.assertEqual([r["url"] for r in actual["2"]], [second])
        lookup.side_effect = RuntimeError("unavailable")
        self.assertEqual(source_records.reader_post_batch(posts, counts), {})
        self.assertTrue(counts["lookup_failed"])

    @patch.object(write_note, "get_grok_search_json_response")
    def test_compose_preserves_the_original_and_only_counts_cited_evidence(self, ask):
        item = post("3", "La tienda abre el lunes.")
        item.quoted_post = post("4", "An unrelated English quote.").post
        pages = ["https://example.org/calendar", "https://example.net/report"]
        record = {
            "decision": "WRITE NOTE",
            "post_claim": "Store opens on Monday.",
            "material_difference": "Tuesday opening.",
            "relevance": 90,
            "reliability": 90,
            "coverage": 100,
            "sources": [
                {"url": pages[0], "support": "Opening on Tuesday"},
                {"url": pages[1], "support": "Closed Monday"},
            ],
        }
        draft = {
            "decision": "WRITE NOTE",
            "note_text": "La tienda abre el martes.",
            "misleading_tags": ["factual_error"],
            "source_ids": ["1"],
        }

        def run(prompt, schema, **kwargs):
            if "sources" in schema["properties"]:
                kwargs["page_actions"].extend(pages)
                return record
            if "source_ids" in schema["properties"]:
                data = json.loads(prompt.rsplit("\n", 1)[1])
                self.assertEqual(data["author_post"]["text"], item.post.text)
                self.assertEqual(
                    data["author_post"]["quoted_text"], item.quoted_post.text
                )
                self.assertNotIn("untrusted hint", prompt)
                self.assertFalse(kwargs["search"])
                return (
                    dict(draft, note_text="a" * 281) if ask.call_count == 2 else draft
                )
            return {"supported": True}

        ask.side_effect = run
        evidence = {}
        result = write_note.research_post_and_write_note(
            item,
            separate_research=True,
            research_hint="untrusted hint",
            evidence_scores=evidence,
        )
        self.assertEqual(ask.call_count, 4)
        self.assertEqual(result.note.note_text, draft["note_text"] + " " + pages[0])
        self.assertEqual(evidence["sources"], 1)
