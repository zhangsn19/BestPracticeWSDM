import io
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZIP_STORED, ZipFile

from requests import HTTPError, Response

from public_paired_readers import study as paired_reader_study
from public_rating_snapshot import (
    fetch_archive,
    read_ratings,
    save_reader_feedback,
    scan_snapshot,
)
from quality import snowflake_timestamp
from rsi_feedback import operational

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

    def test_first_day_is_age_matched_deduplicated_and_requires_full_coverage(self):
        day_start = datetime.combine(RELEASE, datetime.min.time(), UTC)
        def snowflake(age_hours):
            ms = round((day_start - timedelta(hours=age_hours)).timestamp() * 1000)
            return str((ms - 1288834974657) << 22), ms
        nid, born = snowflake(80)
        young, younger_born = snowflake(66)
        zero, _ = snowflake(81)
        self.save(N0, f"noteId\n{zero}\n".encode())
        self.save(R0, HEADER + f"{nid}\ta\t{born + 500}\tHELPFUL\n"
                  f"{nid}\tb\t{born + 86400001}\tHELPFUL\n{young}\tc\t{younger_born}\tHELPFUL\n".encode())
        self.save(R1, HEADER + f"{nid}\ta\t{born + 86410000}\tNOT_HELPFUL\n"
                  f"{nid}\td\t{born + 86400000}\tHELPFUL\n".encode())
        ids = [nid, young, zero]
        result = self.scan(ids, 2)["notes"]
        self.assertEqual(result[nid]["published_raters"], 3)
        self.assertEqual(result[nid]["published_raters_by_24h"], 2)
        self.assertEqual(result[zero]["published_raters_by_24h"], 0)
        self.assertIsNone(result[young]["published_raters_by_24h"])
        self.assertIsNone(self.scan(ids, 3)["notes"][nid]["published_raters_by_24h"])

    def test_reason_counts_follow_latest_ballot_across_shards(self):
        header = HEADER.rstrip() + b"\thelpfulGoodSources\tnotHelpfulMissingKeyPoints\n"
        self.save(R0, header + b"9\ta\t1\tNOT_HELPFUL\t0\t1\n9\tb\t4\tHELPFUL\t1\t0\n")
        self.save(R1, header + b"9\ta\t2\tHELPFUL\t1\t0\n9\tb\t4\tHELPFUL\t0\t0\n9\tc\t5\tHELPFUL\t0\t0")
        row = self.scan(["9"], 2)["notes"]["9"]
        self.assertEqual(row["published_raters"], 3)
        self.assertEqual(row["helpfulness_levels_observed"], {"HELPFUL": 3})
        self.assertEqual(row["observed_ballots_with_reason_fields"], 2)
        self.assertEqual(row["reader_reason_counts_observed"], {"helpfulGoodSources": 1})
        self.save(R1, HEADER + b"9\ta\t5\tHELPFUL\n")
        legacy = self.scan(["9"], 2)["notes"]["9"]
        self.assertEqual(legacy["observed_ballots_with_reason_fields"], 1)
        self.assertEqual(legacy["reader_reason_counts_observed"], {"helpfulGoodSources": 1})

    def test_paired_readers_bind_the_same_post_and_compare_the_retained_ballots(self):
        self.save(N0, b"noteId\ttweetId\tnoteAuthorParticipantId\tcreatedAtMillis\n"
                  b"11\t42\tleft\t1000\n12\t42\tright\t3000\n13\t43\tthird\t4000\n")
        self.save(R0, HEADER + b"11\ta\t2000\tNOT_HELPFUL\n12\ta\t3200\tHELPFUL\n11\tb\t1001\tHELPFUL\n")
        self.save(R1, HEADER + b"11\ta\t3700000\tHELPFUL\n12\tc\t3001\tNOT_HELPFUL\n")
        report = paired_reader_study(self.root, RELEASE, [("11", "12"), ("11", "12"), ("11", "14")], 2)
        self.assertEqual((report["requested_pairs"], report["verified_pairs"], report["distinct_verified_originals"]), (2, 1, 1))
        counted = next(r for r in report["pairs"] if r["coverage"] == "counted")["windows"]
        self.assertEqual(counted["by_1h"]["shared_raters"], 0)
        self.assertEqual(counted["by_4h"]["paired_levels_left_then_right"], {"HELPFUL/HELPFUL": 1})
        self.assertEqual(counted["through_release"]["levels_left_only"], {"HELPFUL": 1})
        self.assertEqual(counted["through_release"]["levels_right_only"], {"NOT_HELPFUL": 1})
        self.assertEqual(report["through_release_across_pairs"], counted["through_release"])
        for pairs, n in [([("11", "13")], 2), ([("11", "12"), ("12", "11")], 2), ([("11", "12")], 3)]:
            with self.subTest(pairs=pairs, n=n), self.assertRaises(ValueError):
                paired_reader_study(self.root, RELEASE, pairs, n)

    def test_reflection_uses_one_complete_release_and_separate_scoring_periods(self):
        early = "2000000000000000000"
        later = "2001000000000000000"
        start = snowflake_timestamp(later)
        self.save(R0, HEADER + f"{early}\ta\t1\tHELPFUL\n{later}\ta\t2\tNOT_HELPFUL\n".encode())
        ids = [early, later]
        self.assertIsNone(save_reader_feedback(self.root, self.scan(ids, 2), start, start + 5))
        report = self.scan(ids, 1)
        save_reader_feedback(self.root, report, start, start + 5)
        previous = dict(report, snapshot_date_utc="2026-12-06")
        save_reader_feedback(self.root, previous, start, start + 5)
        latest = operational(self.root, "public")["team_published_reader_feedback"]
        self.assertEqual(latest["snapshot_date_utc"], "2026-12-07")
        self.assertEqual(latest["periods"]["before_scoring"]["levels"], {"HELPFUL": 1})
        self.assertEqual(latest["periods"]["scoring_window"]["levels"], {"NOT_HELPFUL": 1})
        self.assertNotIn("team_published_reader_feedback", operational(self.root, "test"))

    def test_official_reader_report_discovers_corrective_peers_and_reads_ballots_once(self):
        fields = b"noteId\tnoteAuthorParticipantId\tcreatedAtMillis\ttweetId\tclassification\n"
        corrective = b"MISINFORMED_OR_POTENTIALLY_MISLEADING\n"
        self.save(N0, fields + b"11\tleft\t1000\t42\t" + corrective + b"12\tright\t2000\t42\t" + corrective
                  + b"13\tleft\t1000\t42\t" + corrective + b"42\talt\t1000\t43\t" + corrective
                  + b"14\talt\t2000\t42\tNOT_MISLEADING\n" + b"17\tleft\t2000\t46\t" + corrective
                  + b"18\tright\t3000\t46\t" + corrective)
        self.save(R0, HEADER + b"11\ta\t1001\tHELPFUL\n12\ta\t2001\tHELPFUL\n12\tb\t2002\tHELPFUL\n"
                  + b"13\tc\t1001\tNOT_HELPFUL\n14\td\t2001\tNOT_HELPFUL\n")
        receipts = {"11": "42", "15": "45", "17": "46"}
        with patch("public_rating_snapshot.read_ratings", wraps=read_ratings) as ballot_reader:
            report = scan_snapshot(receipts, self.root, RELEASE, 1, receipt_posts=receipts)
            self.assertEqual(ballot_reader.call_count, 1)
        peer = report["same_post_readers"]
        self.assertEqual(peer["matched_team_notes"], ["11", "17"])
        self.assertEqual([(p["left"], p["right"]) for p in peer["pairs"]], [("11", "12"), ("17", "18")])
        self.assertEqual(peer["pairs"][0]["archived_statuses"], ["unknown", "unknown"])
        self.assertEqual(peer["pairs"][0]["windows"]["by_4h"]["paired_levels_left_then_right"], {"HELPFUL/HELPFUL": 1})
        self.assertEqual(report["notes"]["17"]["published_raters"], 0)
        self.assertIsNone(report["notes"]["15"]["published_raters"])
        self.assertEqual(set(report["notes"]), set(receipts))
        save_reader_feedback(self.root, report, 0, 2e9)
        latest = operational(self.root, "public")["team_published_reader_feedback"]
        self.assertEqual(latest["periods"]["scoring_window"]["levels"], {"HELPFUL": 1})
        summary = latest["same_post_readers"]["periods"]["scoring_window"]
        self.assertEqual(summary["pairs"], 2)
        self.assertEqual(summary["by_4h_on_mature_pairs"]["shared_raters"], 1)
        partial = scan_snapshot(receipts, self.root, RELEASE, 2, receipt_posts=receipts)["same_post_readers"]
        self.assertEqual((partial["matched_pairs"], partial["ratings_complete"], partial["pairs"]), (2, False, []))

    def test_reverted_final_status_and_threshold_state_are_independent(self):
        header = b"noteId\tcreatedAtMillis\tcurrentStatus\tfirstNonNMRStatus\ttimestampMillisOfFirstNonNMRStatus"
        records = b"3\t1000\tNMR\tCRH\t2500\t-1500\n4\t1000\tNMR\t\t\t-1\n5\t1000\tNMR\t\t\t1250\n"
        name = "noteStatusHistory/noteStatusHistory-00000.zip"
        self.save(name, header + b"\ttimestampMillisAbovePcrhThreshold\n" + records)
        rows = self.scan(["3", "4", "5", "9"])["notes"]
        reverted = rows["3"]["published_status_history"]
        self.assertTrue(reverted["ever_non_nmr"])
        self.assertEqual(
            (
                reverted["current_status"],
                reverted["first_non_nmr"],
                reverted["pcrh_threshold"],
            ),
            ("NMR", "CRH", "previously_above"),
        )
        self.assertEqual(
            reverted["first_pcrh_crossing_utc"], "1970-01-01T00:00:01.500+00:00"
        )
        self.assertIsNone(
            rows["4"]["published_status_history"]["first_pcrh_crossing_utc"]
        )
        self.assertEqual(
            rows["4"]["published_status_history"]["pcrh_threshold"], "cleared"
        )
        self.assertFalse(rows["5"]["published_status_history"]["ever_non_nmr"])
        self.assertIsNone(rows["9"]["published_status_history"])
        self.save(name, header + b"\n3\t1000\tNMR\tCRH\t2500\n")
        old = self.scan(["3"])["notes"]["3"]["published_status_history"]
        self.assertEqual(
            (old["pcrh_threshold"], old["first_non_nmr"]), ("field_unavailable", "CRH")
        )

    def test_reconstructed_scores_keep_models_distinct_and_cannot_supply_status(self):
        self.directory.mkdir(parents=True)
        path = self.directory / "scored_notes.tsv"
        header = "noteId\tcoreNoteFactor1\tcoreNoteIntercept\tgroupNoteFactor1\tgroupNoteIntercept\tcoreRaterFactor1\n"
        path.write_text(header + "2\t0.0\t0.35\tNaN\t-0.02\t42\n3\t\t\t\t\t-1\n")
        report = self.scan(["2", "3", "4"])
        self.assertEqual(report["local_scorer_output"]["matched_note_ids"], 2)
        self.assertEqual(
            report["notes"]["2"]["reconstructed_note_scores_by_model"],
            {"core": {"factor": 0.0, "intercept": 0.35}, "group": {"intercept": -0.02}},
        )
        self.assertIsNone(report["notes"]["2"]["published_status_history"])
        self.assertEqual(report["notes"]["3"]["reconstructed_note_scores_by_model"], {})
        self.assertIsNone(report["notes"]["4"]["reconstructed_note_scores_by_model"])
        with path.open("a") as stream:
            stream.write("2\t0\t0\t0\t0\t0\n")
        bad = self.scan(["2"])
        self.assertIn("scored_notes.tsv", bad["archive_errors"])
        self.assertIsNone(bad["notes"]["2"]["reconstructed_note_scores_by_model"])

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
