from unittest import TestCase
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from note_writer import news_lookup, paratera


class NewsRecoveryTests(TestCase):
    def setUp(self):
        self.read = self.enterContext(patch.object(paratera, "read_page", return_value=None))
        self.get = self.enterContext(patch.object(news_lookup.requests, "get"))
        self.response = self.get.return_value.__enter__.return_value
        self.response.status_code = 200
        self.response.raw.read.return_value = b"<rss><channel/></rss>"

    def feed(self, *items):
        self.response.raw.read.return_value = (
            "<rss><channel>" + "".join(
                f'<item><title>{title} - Publisher</title><source url="{home}">Publisher</source>'
                f"<link>{link}</link></item>" for home, title, link in items
            ) + "</channel></rss>"
        ).encode()

    def test_returns_only_publisher_headlines_without_visiting_homepages(self):
        self.read.return_value = """
            <a href="https://nav.example/contact">Contact</a>
            <a class="imagelink" href="https://images.example/photo"></a>
            <a class="title" href="https://news.example/story?id=1&amp;lang=jp#here">Headline</a>
            <a class="title" href="https://news.example/story?id=1&amp;lang=jp">Duplicate</a>
            <a class="title other" href="https://other.example/news/1">Another</a>
        """
        self.assertEqual(news_lookup.recovery_lookup("博物館 & 展覧会", language="ja"), [
            "https://news.example/story?id=1&lang=jp", "https://other.example/news/1"
        ])
        self.read.assert_called_once()
        url = urlsplit(self.read.call_args.args[0])
        self.assertEqual((url.scheme, url.netloc, url.path), ("https", "www.bing.com", "/news/search"))
        self.assertEqual(parse_qs(url.query), {"q": ["博物館 & 展覧会"], "setlang": ["ja-JP"], "cc": ["JP"]})
        self.assertEqual(self.read.call_args.kwargs, {"index": True})
        self.get.assert_not_called()

    def test_rejects_malformed_and_indirect_links_and_bounds_results(self):
        rejected = (
            "https://[", "https://127.0.0.1/path", "https://localhost/path",
            "https://name@news.example/path", "https://news.example:1234/path",
            "http://news.example/path", "//news.example/path", "https://news.example/",
            "https://news.example//path", "https://www.bing.com/redirect",
            "https://www.msn.com/news/article", "https://news.google.com/rss/articles/opaque",
        )
        allowed = [f"https://news{i}.example/article1" for i in range(6)]
        self.read.return_value = "".join(
            f'<a class="title" href="{link}">Headline</a>' for link in [*rejected, *allowed]
        )
        self.assertEqual(news_lookup.recovery_lookup("museum " * 70), allowed[:4])
        self.assertLessEqual(len(parse_qs(urlsplit(self.read.call_args.args[0]).query)["q"][0]), 180)

    def test_locale_fallback_opens_only_publisher_and_matches_unspaced_title(self):
        self.feed(("https://paper.example", "博物館が特別展を開催", "https://news.google.com/rss/articles/token"))
        self.read.side_effect = [None, """
            <a href="//elsewhere.example/item">博物館が特別展を開催</a>
            <a href="/topics/2026"><b>博物館が</b>特別展を開催</a>
        """]
        self.assertEqual(news_lookup.recovery_lookup("博物館の特別展"), ["https://paper.example/topics/2026"])
        self.assertEqual(self.get.call_args.args, ("https://news.google.com/rss/search",))
        self.assertEqual(self.get.call_args.kwargs["params"], {
            "q": "博物館の特別展", "hl": "ja", "gl": "JP", "ceid": "JP:ja"
        })
        self.assertFalse(self.get.call_args.kwargs["allow_redirects"])
        self.assertEqual(self.read.call_args.args[0], "https://paper.example")
        self.assertEqual(self.read.call_count, 2)

    def test_fallback_accepts_only_direct_links_on_the_declared_host(self):
        self.feed(
            ("https://paper.example", "El Museo del Prado", "https://paper.example/cultura/prado"),
            ("https://other.example", "El Museo del Prado", "https://other.example.evil.test/path"),
            ("https://news.example", "El Museo del Prado", "http://news.example/cultura/prado"),
        )
        self.assertEqual(news_lookup.recovery_lookup("museo del prado", language="es"),
                         ["https://paper.example/cultura/prado"])
        self.assertEqual(self.get.call_args.kwargs["params"]["ceid"], "ES:es")
        self.assertEqual(self.get.call_args.kwargs["params"]["hl"], "es")
        opened = [call.args[0] for call in self.read.call_args_list[1:]]
        self.assertCountEqual(opened, ["https://other.example", "https://news.example"])

    def test_default_lookup_still_uses_english_and_original_homepage_check(self):
        self.feed(("https://paper.example", "Weekly exhibition schedule", "https://paper.example/schedule"))
        self.assertEqual(news_lookup.lookup("Weekly exhibition schedule"), [])
        self.assertEqual(self.get.call_args.kwargs["params"], {
            "q": "Weekly exhibition schedule", "hl": "en-US", "gl": "US", "ceid": "US:en"
        })
        self.read.assert_called_once_with("https://paper.example", "", index=True)

    def test_regional_and_script_hints_survive_a_failed_bing_request(self):
        self.read.side_effect = news_lookup.requests.Timeout
        for language, query, hl, edition in (
            ("zh-Hant", "展覽", "zh-TW", "TW:zh-Hant"),
            ("pt_BR", "exposição", "pt-BR", "BR:pt-419"),
            ("en-GB", "museum hours", "en-GB", "GB:en"),
            ("und", "박물관", "ko", "KR:ko"),
            ("", "博物馆", "zh-CN", "CN:zh-Hans"),
            ("", "museum", "en-US", "US:en"),
        ):
            with self.subTest(language=language, query=query):
                self.assertEqual(news_lookup.recovery_lookup(query, language=language), [])
                params = self.get.call_args.kwargs["params"]
                self.assertEqual((params["hl"], params["ceid"]), (hl, edition))

    def test_fallback_caps_publisher_visits(self):
        self.feed(*[(f"https://paper{i}.example", "Museum opening hours", "") for i in range(20)])
        self.assertEqual(news_lookup.recovery_lookup("museum"), [])
        self.assertEqual(self.read.call_count, 5)

    def test_blank_input_and_failed_searches_yield_no_evidence(self):
        self.assertEqual(news_lookup.recovery_lookup("  "), [])
        self.read.assert_not_called()
        self.get.assert_not_called()
        self.response.raw.read.return_value = b"<!DOCTYPE rss><rss><channel/></rss>"
        self.assertEqual(news_lookup.recovery_lookup("museum hours"), [])
        self.get.side_effect = news_lookup.requests.Timeout
        self.assertEqual(news_lookup.recovery_lookup("museum hours"), [])
