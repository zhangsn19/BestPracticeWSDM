from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from note_writer.reader_sources import fetch_excerpt, request_leads, suggested_posts


class ReaderSourceTests(TestCase):
    def test_merge_and_keep_reason_with_source_without_vote_counts(self):
        context = SimpleNamespace(post=SimpleNamespace(post_id="1"), quoted_post=None, in_reply_to_post=None,
            suggested_source_links_with_counts=[
                {"url": "https://x.com/u/status/1/photo/1", "count": "99"},
                {"url": "https://example.org/calendar", "count": "1"},
                {"url": "https://twitter.com/u/status/3?ref=abc", "count": "2"},
                {"url": "https://x.com/u/status/3", "count": "2"},
                {"url": "https://example.org/record", "count": "3"}],
            note_request_suggestions=[
                {"suggestion": "Check date", "source_link": "https://x.com/u/status/4"},
                {"suggestion": "check  DATE", "source_link": "https://twitter.com/u/status/4"},
                {"suggestion": "Check date", "source_link": "https://example.org/calendar"}])
        urls, hints = request_leads(context)
        self.assertEqual(urls, ["https://example.org/record", "https://x.com/u/status/3",
                                "https://example.org/calendar"])
        self.assertEqual(hints, [context.note_request_suggestions[0], context.note_request_suggestions[2]])
        self.assertEqual(suggested_posts(context), ["https://x.com/u/status/3", "https://x.com/u/status/4"])

    def test_source_only_and_invalid_suggestions(self):
        context = SimpleNamespace(post=SimpleNamespace(post_id="1"), quoted_post=None, in_reply_to_post=None,
            suggested_source_links_with_counts=[], note_request_suggestions=[
                {"source_link": "https://x.com/u/status/8"},
                {"source_link": "https://x.com@other.example/doc", "suggestion": "Read the docket"},
                {"source_link": "https://x.com/u/status/1"}, {"source_link": "invalid"}])
        self.assertEqual(request_leads(context), (["https://x.com/u/status/8"], [{"suggestion": "Read the docket"}]))

    def test_suggestions_deduplicate_by_status_and_exclude_known_context(self):
        ctx = SimpleNamespace(
            post=SimpleNamespace(post_id="11"),
            quoted_post=SimpleNamespace(post_id="12"),
            in_reply_to_post=None,
            suggested_source_links_with_counts=[
                {"url": "https://x.com/other/status/11", "count": 100},
                {"url": "https://x.com/other/status/12", "count": 100},
                {"url": "https://x.com@evil.example/user/status/13", "count": 100},
                {"url": "https://twitter.com/author/status/20?lang=en", "count": "1"},
                {"url": "https://x.com/author/status/20", "count": "6"},
                {"url": "https://x.com/i/web/status/30", "count": "7"},
                {"url": "https://x.com/user/status/40", "count": "bad"},
            ],
        )
        self.assertEqual(
            suggested_posts(ctx),
            ["https://x.com/i/web/status/30", "https://x.com/author/status/20"],
        )

    @patch("note_writer.reader_sources.requests.get")
    def test_web_status_link_uses_supported_embed_path(self, get):
        get.return_value.status_code = 404
        self.assertIsNone(fetch_excerpt("https://x.com/i/web/status/30"))
        self.assertEqual(get.call_args.kwargs["params"]["url"], "https://x.com/i/status/30")

    @patch("note_writer.reader_sources.requests.get")
    def test_embedded_paragraph_alone_enters_research(self, get):
        r = get.return_value
        r.status_code = 200
        r.json.return_value = {
            "html": "<p>outside</p><blockquote><p>Document <a>link</a><br>continues</p>attribution</blockquote><script>other</script>",
            "author_name": "Named source",
        }
        url = "https://x.com/author/status/20"
        self.assertEqual(
            fetch_excerpt(url),
            {
                "source_post": url,
                "displayed_author": "Named source",
                "excerpt": "Document link continues",
            },
        )
        self.assertEqual(get.call_args.args[0], "https://publish.x.com/oembed")
        r.status_code = 404
        self.assertIsNone(fetch_excerpt(url))
