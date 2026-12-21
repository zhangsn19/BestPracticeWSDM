import gzip
import io
import zlib
from unittest import TestCase
from unittest.mock import Mock, patch

import urllib3

from note_writer import paratera as gateway

URL = "https://example.org/story"
TEXT = "The city library opens at noon on Tuesday. " * 4
HTML = f"<html><body><p>{TEXT}</p></body></html>".encode()
LIMIT = 1024 * 1024


def page(data=HTML, encoding="identity"):
    return urllib3.HTTPResponse(
        status=200,
        body=io.BytesIO(data),
        headers={"Content-Type": "text/html", "Content-Encoding": encoding},
        preload_content=False,
    )


def redirect(location):
    return urllib3.HTTPResponse(
        status=301,
        body=io.BytesIO(),
        headers={"Location": location},
        preload_content=False,
    )


def dns_result(*addresses):
    result = Mock(status_code=200)
    result.json.return_value = {"Answer": [{"type": 1, "data": ip} for ip in addresses]}
    return result


class PageRecoveryTests(TestCase):
    def setUp(self):
        self.dns = self.enterContext(
            patch.object(gateway.requests, "get", return_value=dns_result("8.8.8.8"))
        )
        self.pool = self.enterContext(
            patch.object(gateway.urllib3, "HTTPSConnectionPool")
        )
        self.request = self.pool.return_value.__enter__.return_value.request

    def test_compressed_html_uses_the_same_parser_and_index(self):
        for encoding, compress in (("GZip", gzip.compress), ("deflate", zlib.compress)):
            with self.subTest(encoding=encoding):
                self.request.side_effect = [
                    page(compress(HTML), encoding),
                    page(compress(HTML), encoding),
                    page(compress(b"<title>Captcha</title>" + HTML), encoding),
                ]
                self.assertEqual(gateway.read_page(URL, "library"), TEXT.strip())
                self.assertEqual(gateway.read_page(URL, "", index=True), HTML.decode())
                self.assertIsNone(gateway.read_page(URL, "library"))

    def test_incomplete_corrupt_or_extra_streams_are_not_evidence(self):
        compressed = gzip.compress(HTML)
        corrupt = bytearray(compressed)
        corrupt[-8] ^= 1  # Bad checksum, with the full HTML payload still present.
        for encoding, data in (
            ("br", HTML),
            ("gzip, deflate", compressed),
            ("gzip", HTML),
            ("gzip", corrupt),
            ("gzip", compressed[:-1]),
            ("gzip", compressed + compressed),
            ("deflate", compressed),
            ("deflate", zlib.compress(HTML) + b"junk"),
            ("deflate", zlib.compress(HTML)[:-2]),
        ):
            with self.subTest(encoding=encoding, size=len(data)):
                self.request.return_value = page(data, encoding)
                self.assertIsNone(gateway.read_page(URL, "", index=True))

    def test_wire_and_output_limits_are_independent(self):
        exact = b"a" * LIMIT
        self.request.return_value = page(exact + b"b")
        self.assertEqual(gateway.read_page(URL, "", index=True), exact.decode())
        self.request.return_value = page(gzip.compress(exact), "gzip")
        self.assertEqual(gateway.read_page(URL, "", index=True), exact.decode())
        for data in (zlib.compress(exact + b"b"), zlib.compress(exact, level=0)):
            self.request.return_value = page(data, "deflate")
            self.assertIsNone(gateway.read_page(URL, "", index=True))

    def test_slow_compressed_response_does_not_extend_read_budget(self):
        self.request.return_value = page(gzip.compress(HTML), "gzip")
        with patch.object(gateway, "time") as clock:
            clock.monotonic.side_effect = [0, 7]
            self.assertIsNone(gateway.read_page(URL, "", index=True))

    def test_canonical_redirects_recheck_dns_and_pin_tls_for_each_request(self):
        hosts = ["example.org", "www.example.org", "example.org"]
        ips = ["8.8.8.8", "1.1.1.1", "8.8.4.4"]
        self.dns.side_effect = [dns_result(ip) for ip in ips]
        self.request.side_effect = [
            redirect("//WWW.example.org/new"),
            redirect("https://example.org/final?lang=en"),
            page(),
        ]
        self.assertEqual(gateway.read_page(URL, "library"), TEXT.strip())
        self.assertEqual(
            [call.kwargs["params"]["name"] for call in self.dns.call_args_list], hosts
        )
        for host, ip, pool, request in zip(
            hosts,
            ips,
            self.pool.call_args_list,
            self.request.call_args_list,
            strict=True,
        ):
            self.assertEqual(pool.args, (ip,))
            self.assertEqual(pool.kwargs["server_hostname"], host)
            self.assertEqual(pool.kwargs["assert_hostname"], host)
            self.assertEqual(pool.kwargs["cert_reqs"], "CERT_REQUIRED")
            self.assertEqual(request.kwargs["headers"]["Host"], host)
            self.assertFalse(request.kwargs["redirect"])
            self.assertFalse(request.kwargs["retries"])
            self.assertFalse(request.kwargs["preload_content"])
            self.assertEqual(request.kwargs["timeout"].read_timeout, 6)
        self.assertEqual(self.request.call_args.args, ("GET", "/final?lang=en"))

    def test_noncanonical_or_unsafe_redirects_stop_before_second_dns_lookup(self):
        for target in (
            "http://www.example.org/",
            "https://www.example.org:443/",
            "https://user@www.example.org/",
            "https://news.example.org/",
            "https://www.example.org.other.net/",
            "https://www.www.example.org/",
            "https://other.net/",
        ):
            with self.subTest(target=target):
                self.dns.reset_mock()
                self.request.side_effect = [redirect(target), page()]
                self.assertIsNone(gateway.read_page(URL, "library"))
                self.dns.assert_called_once()

    def test_new_host_with_a_private_dns_answer_is_rejected(self):
        self.dns.side_effect = [
            dns_result("8.8.8.8"),
            dns_result("1.1.1.1", "127.0.0.1"),
        ]
        self.request.side_effect = [redirect("https://www.example.org/"), page()]
        self.assertIsNone(gateway.read_page(URL, "library"))
        self.assertEqual(self.dns.call_count, 2)
        self.pool.assert_called_once()

    def test_canonical_redirects_share_the_same_hop_limit(self):
        self.request.side_effect = [
            redirect("//www.example.org/new"),
            redirect("/next"),
            redirect(URL),
            page(),
        ]
        self.assertIsNone(gateway.read_page(URL, "library"))
        self.assertEqual(self.request.call_count, 3)
