import io
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZIP_STORED, ZipFile

from requests import HTTPError, Response

from public_rating_snapshot import fetch_archive, scan_snapshot

RELEASE = date(2026, 12, 7)
HEADER = b"noteId\traterParticipantId\tcreatedAtMillis\thelpfulnessLevel\n"
R0 = "noteRatings/ratings-00000.zip"
R1 = "noteRatings/ratings-00001.zip"
N0 = "notes/notes-00000.zip"


def archive_bytes(name, content):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_STORED) as archive:
        archive.writestr(Path(name).stem + ".tsv", content)
    return buffer.getvalue()


class SnapshotTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.directory = self.root / RELEASE.strftime("%Y/%m/%d")

    def save(self, name, data):
        path = self.directory / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(archive_bytes(name, data))
        return path

    def scan(self, ids, n=None, fetch=()):
        return scan_snapshot(ids, self.root, RELEASE, n, fetch=fetch)

    def test_distinct_raters_merge_latest_and_ties_across_shards(self):
        self.save(R0, HEADER + b"9\ta\t2\tHELPFUL\n9\tb\t8\tNOT_HELPFUL\n")
        self.save(
            R1, HEADER + b"9\ta\t3\tSOMEWHAT_HELPFUL\n9\tb\t8\tHELPFUL\n9\tc\t1\tOTHER"
        )
        row = self.scan(["9"], 2)["notes"]["9"]
        self.assertEqual(row["status"], "counted")
        self.assertEqual(row["published_raters"], 3)
        self.assertEqual(
            row["helpfulness_levels_observed"], {"SOMEWHAT_HELPFUL": 1, "UNKNOWN": 2}
        )

    def test_targets_in_first_column_across_chunks_and_without_final_newline(self):
        body = b"15\t1\t1\tHELPFUL\n2\t1\t1\tHELPFUL\t"
        body += b"x" * (2**20 - len(body) - 3)
        body += b"\n1\tp\t3\tHELPFUL\r\n1\tq\t4\tNOT_HELPFUL"
        self.save(R0, HEADER + body)
        self.assertEqual(self.scan(["1"], 1)["notes"]["1"]["published_raters"], 2)

    def test_zero_requires_release_membership_and_complete_inventory(self):
        self.save(R0, HEADER + b"2\tperson\t2\tHELPFUL\n")
        self.save(N0, b"noteId\tsummary\n3\tx\n")
        for n in (None, 2):
            rows = self.scan(["2", "3"], n)["notes"]
            self.assertEqual(rows["2"]["status"], "partial")
            self.assertIsNone(rows["2"]["published_raters"])
            self.assertEqual(rows["2"]["observed_at_least"], 1)
            self.assertEqual(rows["3"]["status"], "ratings_inventory_incomplete")
            self.assertIsNone(rows["3"]["observed_at_least"])
        report = self.scan(["2", "3", "4"], 1)
        self.assertEqual(report["notes"]["3"]["published_raters"], 0)
        self.assertEqual(report["notes"]["4"]["status"], "note_membership_unverified")
        self.assertIsNone(report["notes"]["4"]["published_raters"])
        prior = scan_snapshot(["2"], self.root, RELEASE - timedelta(days=1), 1)
        self.assertEqual(prior["scanned_ratings_shards"], [])
        self.save(R1, HEADER)
        self.assertEqual(self.scan(["2"], 1)["notes"]["2"]["status"], "partial")

    def test_invalid_tail_discards_early_matches_and_requested_cache_recovers(self):
        rows = HEADER + b"7\tx\t1\tHELPFUL\n" + b"4\ta\t2\tHELPFUL\n" * 80000
        path = self.save(R0, rows)
        data = bytearray(path.read_bytes())
        data[data.rindex(b"HELPFUL")] ^= 1
        path.write_bytes(data)
        bad = self.scan(["7"], 1)
        self.assertIn(R0, bad["archive_errors"])
        self.assertIsNone(bad["notes"]["7"]["observed_at_least"])
        self.save(R1, HEADER + b"7\ty\t2\tHELPFUL")
        self.assertEqual(self.scan(["7"], 2)["notes"]["7"]["observed_at_least"], 1)
        with patch(
            "public_rating_snapshot.fetch_archive",
            side_effect=lambda *a: self.save(R0, rows),
        ) as repair:
            self.assertEqual(
                self.scan(["7"], 2, [R0])["notes"]["7"]["published_raters"], 2
            )
            self.scan(["7"], 2, [R0])
            repair.assert_called_once()

    def test_new_note_never_triggers_download_or_zero(self):
        cutoff = datetime(2026, 12, 6, tzinfo=UTC)
        nid = str((int(cutoff.timestamp()) * 1000 - 1288834974657) << 22)
        with patch("public_rating_snapshot.fetch_archive") as fetch:
            report = self.scan([nid], 1, [R0, N0])
            self.assertEqual(report["notes"][nid]["status"], "newer_than_snapshot")
            self.assertIsNone(report["notes"][nid]["published_raters"])
            self.assertEqual(
                report["latest_possible_data_cutoff_exclusive"], cutoff.isoformat()
            )
            with self.assertRaises(ValueError):
                self.scan([nid], 1, ["../elsewhere"])
            fetch.assert_not_called()

    def test_failed_notes_download_does_not_affect_confirmed_ratings(self):
        self.save(R0, HEADER + b"1\tp\t1\tHELPFUL")
        response = Response()
        response.status_code = 404
        with patch(
            "public_rating_snapshot.fetch_archive",
            side_effect=HTTPError(response=response),
        ):
            result = self.scan(["1", "2"], 1, [N0])
        self.assertEqual(result["archive_errors"][N0], "HTTP 404")
        self.assertEqual(result["notes"]["1"]["published_raters"], 1)
        self.assertEqual(result["notes"]["2"]["status"], "note_membership_unverified")


def response(status, body, **headers):
    r = Response()
    r.status_code = status
    r.headers.update(headers)
    r._content = body
    r._content_consumed = True
    return r


class DownloadTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.data = archive_bytes(R0, HEADER)
        session = patch("public_rating_snapshot.requests.Session")
        self.get = session.start().return_value.__enter__.return_value.get
        self.addCleanup(session.stop)

    def parts(self, last_tag):
        cut, size = 32, len(self.data)
        return [
            response(
                206,
                self.data[:cut],
                **{"Content-Range": f"bytes 0-{cut - 1}/{size}", "ETag": '"v1"'},
            ),
            response(
                206,
                self.data[cut:],
                **{"Content-Range": f"bytes {cut}-{size - 1}/{size}", "ETag": last_tag},
            ),
        ]

    def test_range_and_full_download(self):
        self.get.side_effect = self.parts('"v1"')
        fetch_archive(self.directory, RELEASE, R0)
        path = self.directory / R0
        self.assertEqual(path.read_bytes(), self.data)
        second = self.get.call_args_list[1]
        self.assertEqual(second.kwargs["headers"]["If-Range"], '"v1"')
        self.assertEqual(
            second.kwargs["headers"]["Range"], f"bytes=32-{len(self.data) - 1}"
        )
        self.assertEqual(
            second.args,
            ("https://ton.twimg.com/birdwatch-public-data/2026/12/07/" + R0,),
        )
        self.get.side_effect = [response(200, self.data)]
        fetch_archive(self.directory, RELEASE, R0)
        self.assertEqual(path.read_bytes(), self.data)

    def test_invalid_transfers_preserve_previous_file(self):
        path = self.directory / R0
        path.parent.mkdir()
        path.write_bytes(b"previous")
        for responses in (
            self.parts('"changed"'),
            [response(206, self.data, **{"Content-Range": "bytes 1-2/100"})],
            [response(200, self.data, **{"Content-Length": str(len(self.data) + 1)})],
            [response(200, archive_bytes(N0, b"wrong member"))],
        ):
            with self.subTest(headers=responses[-1].headers):
                self.get.side_effect = responses
                with self.assertRaises(ValueError):
                    fetch_archive(self.directory, RELEASE, R0)
                self.assertEqual(path.read_bytes(), b"previous")
                self.assertEqual(list(path.parent.iterdir()), [path])
