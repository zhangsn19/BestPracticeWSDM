from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from public_writer_enrollment import reconcile

DAY = date(2026, 12, 9)
BOARD_DAY = date(2026, 12, 7)
STATUS = "noteId\tnoteAuthorParticipantId\tcurrentStatus\n"
ENROLLMENT = "participantId\tenrollmentState\ttimestampOfLastStateChange\n"


class WriterEnrollmentTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def save(self, day, table, content, number=0):
        path = self.root / day.strftime("%Y/%m/%d") / table / f"{table}-{number:05}.zip"
        path.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(path, "w") as z:
            z.writestr(path.stem + ".tsv", content)

    def test_receipts_anchor_writer_and_board_uses_its_own_release(self):
        self.save(DAY, "noteStatusHistory", STATUS + "8\tw.1\tNMR\n80\tother\tCRH\n")
        self.save(DAY, "noteStatusHistory", STATUS + "9\tw.1\tCRH\n", number=1)
        self.save(DAY, "userEnrollment", ENROLLMENT + "wx1\tearnedOut\t3000\nw.1\tapiEarnedIn\t2000\n")
        self.save(BOARD_DAY, "userEnrollment", ENROLLMENT + "wx1\tapiEarnedIn\t1000\n")
        view = reconcile(["8", "9", "12", "8"], self.root, DAY, board_day=BOARD_DAY)
        self.assertEqual(view["matched_note_ids"], ["8", "9"])
        self.assertEqual(view["authenticated_notes"], 3)
        self.assertEqual(view["archive_statuses_on_matched_notes"], {"NMR": 1, "CRH": 1})
        self.assertEqual(view["enrollment"]["last_state_change_utc"], "1970-01-01T00:00:02+00:00")
        self.assertEqual(view["enrollment"]["enrollment_state"], "apiEarnedIn")
        self.assertEqual(view["organizer_release_enrollment"]["match"], "absent_from_scanned_shards")
        self.assertIsNone(view["organizer_release_enrollment"]["enrollment_state"])

    def test_missing_and_ambiguous_rows_do_not_supply_enrollment(self):
        self.assertEqual(reconcile(["8"], self.root, DAY)["writer_match"], "no_cached_status_shards")
        self.save(DAY, "noteStatusHistory", STATUS + "8\ta\tNMR\n9\tb\tCRH\n")
        self.assertEqual(reconcile(["80"], self.root, DAY)["writer_match"], "no_matching_notes")
        self.assertIsNone(reconcile(["8", "9"], self.root, DAY)["enrollment"])
        self.assertEqual(reconcile(["8"], self.root, DAY)["enrollment"]["match"], "no_cached_shards")
        self.save(DAY, "userEnrollment", ENROLLMENT + "a\tapiEarnedIn\t1000\na\tearnedOut\t2000\n")
        view = reconcile(["8"], self.root, DAY)["enrollment"]
        self.assertEqual(view["match"], "ambiguous")
        self.assertIsNone(view["enrollment_state"])

    def test_fetches_only_missing_shards_and_reuses_matching_release(self):
        self.save(DAY, "noteStatusHistory", STATUS + "8\ta\tNMR\n")

        def download(directory, day, name):
            self.assertEqual(directory, self.root / day.strftime("%Y/%m/%d"))
            self.assertEqual(name, "userEnrollment/userEnrollment-00000.zip")
            self.save(day, "userEnrollment", ENROLLMENT + "a\tapiEarnedIn\t1000\n")

        with patch("public_writer_enrollment.fetch_archive", side_effect=download) as fetch:
            reconcile(["8"], self.root, DAY, board_day=DAY, fetch_missing=True)
            view = reconcile(["8"], self.root, DAY, board_day=BOARD_DAY, fetch_missing=True)
        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(view["organizer_release_enrollment"]["enrollment_state"], "apiEarnedIn")

        self.save(BOARD_DAY, "userEnrollment", "wrong_header\na\n")
        damaged = reconcile(["8"], self.root, DAY, board_day=BOARD_DAY)
        self.assertEqual(damaged["enrollment"]["enrollment_state"], "apiEarnedIn")
        self.assertEqual(damaged["organizer_release_enrollment"]["match"], "archive_error")

    def test_duplicate_note_rows_and_failed_archive_fetch_remain_unresolved(self):
        self.save(DAY, "noteStatusHistory", STATUS + "8\ta\tNMR\n")
        self.save(DAY, "userEnrollment", ENROLLMENT + "a\tapiEarnedIn\t1000\n")
        with patch("public_writer_enrollment.fetch_archive", side_effect=OSError("unavailable")):
            view = reconcile(["8"], self.root, DAY, board_day=BOARD_DAY, fetch_missing=True)
        self.assertEqual(view["enrollment"]["enrollment_state"], "apiEarnedIn")
        self.assertIsNone(view["organizer_release_enrollment"]["enrollment_state"])
        self.save(DAY, "noteStatusHistory", STATUS + "8\ta\tNMR\n", number=1)
        with self.assertRaises(ValueError):
            reconcile(["8"], self.root, DAY)
