from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest import TestCase
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from note_writer import paratera, web_lookup

RESULT = '<a class="result__a" href="https://paper.example/story">Headline</a>'


class WebLookupTests(TestCase):
    def setUp(self):
        self.read = self.enterContext(patch.object(paratera, "read_page", return_value=RESULT))
        self.enterContext(patch.object(web_lookup, "_suspended", Event()))
        self.enterContext(patch.object(web_lookup, "_next_request", 0.0))

    def test_only_organic_links_and_single_decoding(self):
        self.read.return_value = """
            <a href="https://menu.example/navigation">Other links</a>
            <a class="result__snippet" href="https://snippet.example/item">Snippet</a>
            <div class="result result--ad"><div><h2>
                <a class="result__a" href="https://paid.example/link">Ad</a>
            </h2></div></div>
            <a class="result__a" href="//duckduckgo.com/y.js?ad_domain=shop.example">Ad</a>
            <a class="result__a other" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fpaper.example%2Fstory%3Fv%3Da%252Fb%26x%3D2%23part&amp;rut=abc">Text</a>
            <a class="result__a" href="https://PAPER.example/duplicate">Duplicate</a>
            <a class="result__a" href="https://museum.example/date?m=5&amp;day=1#top">More</a>
        """
        self.assertEqual(web_lookup.lookup("  展览 & A+B  "), [
            "https://paper.example/story?v=a%2Fb&x=2", "https://museum.example/date?m=5&day=1"
        ])
        self.read.assert_called_once()
        url, question = self.read.call_args.args
        self.assertEqual((question, self.read.call_args.kwargs), ("", {"index": True}))
        parts = urlsplit(url)
        self.assertEqual((parts.scheme, parts.netloc, parts.path), ("https", "html.duckduckgo.com", "/html/"))
        self.assertEqual(parse_qs(parts.query), {"q": ["展览 & A+B"]})

    def test_filters_unusable_leads_and_caps_hosts_and_query(self):
        rejected = [
            "https://[", "https://127.0.0.1/page", "https://home.example/?query=1",
            "http://paper.example/story", "https://name@news.example/path",
            "https://news.google.com/rss/articles/id", "https://duckduckgo.com/about",
            "https://html.duckduckgo.com/html/?q=test", "//duckduckgo.com/l/?uddg=http%3A%2F%2Fhttp.example%2Fitem",
            "https://duckduckgo.com/l/?uddg=https%3A%2F%2Fduckduckgo.com%2Fy.js%3Fad_domain%3Dshop.example",
            "//duckduckgo.com/l/?uddg=https%253A%252F%252Ftwice.example%252Fstory",
        ]
        allowed = [f"https://paper{i}.example/story" for i in range(6)]
        self.read.return_value = "".join(
            f'<a class="result__a" href="{link}">Title</a>' for link in [*rejected, *allowed]
        )
        self.assertEqual(web_lookup.lookup("museum " * 80), allowed[:4])
        self.assertLessEqual(len(parse_qs(urlsplit(self.read.call_args.args[0]).query)["q"][0]), 180)

    def test_blank_input_and_busy_gate_skip_network(self):
        self.assertEqual(web_lookup.lookup("   "), [])
        with patch.object(web_lookup, "_gate") as gate:
            gate.acquire.return_value = False
            self.assertEqual(web_lookup.lookup("museum"), [])
            gate.acquire.assert_called_once_with(timeout=52)
        self.read.assert_not_called()
        self.assertTrue(web_lookup.available())

    def test_ordinary_empty_search_does_not_suspend(self):
        self.read.return_value = "<div>No results found</div>"
        self.assertEqual(web_lookup.lookup("museum"), [])
        self.read.assert_called_once()
        self.assertTrue(web_lookup.available())

    def test_denial_terms_in_the_query_and_snippet_do_not_suspend(self):
        self.read.return_value = """
            <title>captcha at DuckDuckGo</title>
            <a class="result__snippet">Access denied. Verify you are human.</a>
        """ + RESULT
        self.assertEqual(web_lookup.lookup("captcha"), ["https://paper.example/story"])
        self.assertTrue(web_lookup.available())

    def test_denials_and_read_errors_stop_future_requests(self):
        for denial in (None, TimeoutError(), "<title>Access denied</title>" + RESULT,
                       '<div class="anomaly-modal__title">Check</div>', "<h1>403 Forbidden</h1>",
                       "<html>Too many requests</html>", "<form id='captcha'></form>",
                       '<form id="challenge-form" action="/anomaly.js"></form>' + RESULT):
            with self.subTest(denial=denial), patch.object(web_lookup, "_suspended", Event()), \
                    patch.object(web_lookup, "_next_request", 0.0):
                self.read.reset_mock()
                self.read.side_effect = [denial, RESULT]
                self.assertEqual(web_lookup.lookup("museum"), [])
                self.assertFalse(web_lookup.available())
                self.assertEqual(web_lookup.lookup("other"), [])
                self.read.assert_called_once()

    def test_suspension_interrupts_a_waiting_request(self):
        with patch.object(web_lookup, "monotonic", return_value=10.0), \
                patch.object(web_lookup._suspended, "wait", return_value=True) as wait:
            web_lookup._next_request = 12.0
            self.assertEqual(web_lookup.lookup("museum"), [])
            wait.assert_called_once_with(2.0)
        self.read.assert_not_called()

    def test_workers_share_spacing_but_can_overlap_reads(self):
        started, done = Event(), Event()
        clock, starts = [10.0], []

        def advance(delay):
            clock[0] += delay
            return False

        def read(url, question, *, index):
            starts.append(clock[0])
            if len(starts) == 1:
                started.set()
                done.wait(2)
            return RESULT

        self.read.side_effect = read
        with patch.object(web_lookup, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(web_lookup._suspended, "wait", side_effect=advance), \
                ThreadPoolExecutor(2) as pool:
            first = pool.submit(web_lookup.lookup, "first")
            try:
                self.assertTrue(started.wait(1))
                second = pool.submit(web_lookup.lookup, "second")
                self.assertEqual(second.result(timeout=1), ["https://paper.example/story"])
            finally:
                done.set()
            self.assertEqual(first.result(timeout=1), ["https://paper.example/story"])
        self.assertEqual(starts, [10.0, 13.0])
