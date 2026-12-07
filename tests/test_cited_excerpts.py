from unittest import TestCase
from unittest.mock import patch

from note_writer.reader_sources import fetch_excerpt, verification_excerpts
from validate_cited_excerpts import compare, sample, summarize

A = "https://x.com/first/status/2"
B = "https://x.com/second/status/3"
C = "https://x.com/target/status/1"


class CitedExcerptTests(TestCase):
    @patch("note_writer.reader_sources.fetch_excerpt")
    def test_verifier_bounds_distinct_external_statuses_and_records_coverage(self, fetch):
        excerpt = {"source_post": A, "excerpt": "Words"}
        fourth = "https://x.com/author/status/4"
        links = [C, A, A.replace("x.com", "twitter.com"), B, fourth, "https://x.com/author/status/5"]
        fetch.side_effect = [excerpt, None, ValueError("Invalid response")]
        counts = {}
        self.assertEqual(verification_excerpts("1", links, counts), [excerpt])
        self.assertEqual([call.args[0] for call in fetch.call_args_list], [A, B, fourth])
        self.assertEqual(counts, {"eligible": 4, "requested": 3, "returned": 1, "errors": 1})

    @patch("note_writer.reader_sources.requests.get")
    def test_embed_requires_fetched_status_id_and_reads_canonical_status(self, get):
        res = get.return_value
        res.status_code = 200
        res.json.return_value = {
            "url": B,
            "html": "<blockquote><p>Words</p></blockquote>",
        }
        with self.assertRaises(ValueError):
            fetch_excerpt(A, verify_status_id=True)
        self.assertEqual(
            get.call_args.kwargs["params"]["url"], "https://x.com/i/status/2"
        )
        self.assertFalse(get.call_args.kwargs["allow_redirects"])
        res.json.return_value["url"] = "https://twitter.com/renamed/status/2"
        self.assertEqual(fetch_excerpt(A, verify_status_id=True)["excerpt"], "Words")

    def test_conditions_get_only_their_own_excerpts_and_skip_target_self_citation(self):
        refs = {"1": (0, "Target claim", [A, C]), "9": (0, "Other claim", [B])}
        rendered = {
            "2": ("available", {"source_post": A, "excerpt": "first"}),
            "3": ("available", {"source_post": B, "excerpt": "second"}),
        }
        calls = []

        def verify(prose, links, model, *, excerpts=()):
            self.assertEqual(prose, "Target claim")
            calls.append((tuple(links), tuple(x["source_post"] for x in excerpts)))
            return {
                "verdict": "supported"
                if set(links) == {A, C} and excerpts
                else "unsupported"
            }

        with patch("validate_cited_excerpts.verify", side_effect=verify):
            case = compare("1", refs, "9", rendered, "model")
        self.assertCountEqual(
            calls, [((A, C), ()), ((A, C), (A,)), ((B,), ()), ((B,), (B,))]
        )
        report = summarize([case])
        self.assertEqual(report["original"]["changed_to_supported"], 1)
        self.assertEqual(report["substituted"]["excerpt_supported"], 0)
        with patch(
            "validate_cited_excerpts.verify", return_value={"verdict": "unsupported"}
        ) as check:
            case = compare("1", refs, None, {"2": ("error", None)}, "model")
        check.assert_called_once()
        self.assertEqual(
            summarize([case])["original"]["complete_pairs_with_excerpt"], 0
        )

    def test_disjoint_sampling_uses_earliest_reference_before_citation_filter(self):
        base = 1288834974657

        def row(i, p, t, link):
            return {
                "noteId": str(i),
                "tweetId": str(p),
                "createdAtMillis": str(base + t),
                "summary": "Correction " + link,
                "classification": "MISINFORMED_OR_POTENTIALLY_MISLEADING",
                "noteAuthorParticipantId": "api",
            }

        notes = [
            row(10, 1, 1, A),
            row(11, 4, 2, B),
            row(12, 4, 1, "https://example.org/story"),
            row(13, 7, 1, B),
            row(14, 8, 1, A),
            row(15, 9, 1, A),
        ]
        history = [
            dict(
                n,
                firstNonNMRStatus="CRH",
                timestampMillisOfFirstNonNMRStatus=str(base + 300),
            )
            for n in notes
            if n["noteId"] != "15"
        ]
        _, groups, sizes = sample(
            notes, history, {"api"}, base, base + 1000, {"1"}, {"1", "7"}, 10
        )
        self.assertEqual(
            groups, {"prior_complete_pairs": ["1"], "independent_posts": ["8"]}
        )
        self.assertEqual(sizes["independent_posts"], 1)
