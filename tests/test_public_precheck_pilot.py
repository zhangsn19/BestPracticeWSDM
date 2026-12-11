from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import compete
import public_precheck_pilot as pilot
import rsi
from data_models import Post, PostWithContext, ProposedMisleadingNote
from draft import Draft


class PublicPrecheckPilotTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.log = self.folder / "trace"
        self.db = rsi.connect(self.folder / "writer.db")
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        self.now = compete.START - 7200
        self.db.execute(
            "INSERT INTO state VALUES(?,?)", (pilot.ARM, str(self.now - 100))
        )
        self.db.commit()

    def add(self, pid, score=-0.1, *, seen=None, revision=False, assigned=None):
        pid = str(pid)
        created = self.now - 3600
        post = PostWithContext(
            post=Post(
                post_id=pid,
                text="Catalogue date",
                author_id="5",
                media=[],
                created_at=datetime.fromtimestamp(created, UTC),
            )
        )
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO public_feed_impressions VALUES(?,?,?,?)",
                (pid, self.now if seen is None else seen, created, 100000),
            )
        note = ProposedMisleadingNote(
            post_id=pid,
            note_text="The 2020 catalogue dates this drawing to 1850. https://example.org/catalogue",
            misleading_tags=["factual_error"],
        )
        near = Draft("nonpositive", note, score, True)
        initial = Draft("nonpositive", note, -1, True) if revision else near
        decision = Draft("skipped", scored_revision=near if revision else None)
        with patch.object(compete.time, "time", return_value=self.now):
            compete.remember(
                self.db,
                "public",
                post,
                rsi.Trial(1, "model", "a", "b", "screen"),
                (initial, None, None, decision),
                "public/model",
                assignment=assigned,
                precheck_pilot=True,
            )
        return post

    def update(self, posts, verdict):
        with (
            patch.object(pilot.time, "time", return_value=self.now),
            patch.object(pilot, "verify_positive", return_value=verdict),
        ):
            return pilot.step(self.db, "model", posts, self.log, (), compete.START)

    def test_frozen_assignments_band_limits_and_receipt_provenance(self):
        for i, score in enumerate([-0.251, 0.001, float("nan")]):
            self.add(i, score)
        self.add(8, seen=self.now - 110)
        self.add(9, assigned="incumbent")
        posts = [self.add(10, -0.25, revision=True), self.add(11, 0)] + [
            self.add(i) for i in range(12, 18)
        ]
        self.add(10, -0.2)
        data = list(
            self.db.execute(
                "SELECT post,arm,stage,score FROM public_precheck_pilot ORDER BY post"
            )
        )
        self.assertEqual(len(data), 6)
        self.assertEqual(tuple(data[0])[2:], ("rewrite", -0.25))
        for i in (0, 2, 4):
            self.assertEqual({data[i][1], data[i + 1][1]}, {"usual", "allow_verified"})
        for _ in data:
            self.assertEqual(self.update(posts, "gateway_pages"), 1)
        self.assertEqual(self.update(posts, "gateway_pages"), 0)
        self.assertEqual(
            self.db.execute(
                "SELECT count(*) FROM submissions WHERE arm=?", (pilot.ARM,)
            ).fetchone()[0],
            3,
        )
        self.assertEqual(
            self.db.execute(
                "SELECT count(*) FROM public_precheck_pilot WHERE score>0"
            ).fetchone()[0],
            0,
        )
        pid, digest = self.db.execute(
            "SELECT post,draft_digest FROM submissions LIMIT 1"
        ).fetchone()
        nid = str((int(self.now * 1000) - 1288834974657) << 22)
        with self.db:
            self.db.execute(
                "UPDATE submissions SET note_id=?,stage='confirmed',receipt_digest=draft_digest,rating='CRH' WHERE post=?",
                (nid, pid),
            )
            self.db.execute(
                "INSERT INTO public_rating_receipts VALUES(?,?,?,?,?,?)",
                (nid, pid, digest, 72, "CRH", 72 * 3600),
            )
        m = pilot.metrics(self.db, self.now + 100 * 3600, compete.START)["arms"][
            "allow_verified"
        ]
        self.assertEqual(
            (
                m["mature_assigned"],
                m["confirmed_exact_pilot_text"],
                m["pilot_text_at_72h/CRH"],
            ),
            (3, 1, 1),
        )
        with self.db:
            self.db.execute(
                "UPDATE submissions SET receipt_digest='other' WHERE post=?", (pid,)
            )
        self.assertFalse(
            pilot.metrics(self.db, self.now + 100 * 3600, compete.START)["arms"][
                "allow_verified"
            ]["pilot_text_at_72h/CRH"]
        )

    def test_review_errors_retry_same_case_and_close_at_start(self):
        posts = [self.add(51), self.add(52)]
        with (
            patch.object(pilot.time, "time", return_value=self.now),
            patch.object(pilot, "verify_positive", side_effect=TimeoutError),
        ):
            self.assertEqual(
                pilot.step(self.db, "model", posts, self.log, [], compete.START), 1
            )
        self.assertEqual(self.update(posts, None), 1)
        self.assertEqual(self.update(posts, "mixed"), 0)
        self.now += 301
        self.assertEqual(self.update(posts, None), 1)
        self.assertEqual(
            self.db.execute("select count(*) from submissions").fetchone()[0], 0
        )
        late = self.add(53)
        self.now = compete.START
        self.assertEqual(self.update([late], "mixed"), 0)
        self.assertFalse(list(pilot.pending(self.db, "model", self.now, compete.START)))

    @patch("public_source_review.review_for_public_send", new=Mock(return_value="approved"))
    def test_dispatch_priority_expiry_and_stop(self):
        posts = [self.add(41), self.add(42), self.add(43), self.add(44)]
        for _ in posts:
            self.update(posts, "gateway_pages")
        with self.db:
            self.db.execute("""INSERT INTO submissions(mode,post,arm,stage,at,created,body) SELECT
                mode,'99','incumbent','ready',at,created-30,json_set(body,'$.post_id','99') FROM submissions LIMIT 1""")
        # Observe which row the ordinary queue selects, without publishing.
        with (
            patch.object(compete.time, "time", return_value=self.now),
            patch.object(compete, "submit_note", side_effect=TimeoutError),
        ):
            compete.flush(self.db, self.log, "public")
        self.assertEqual(
            self.db.execute("SELECT stage FROM submissions WHERE post='99'").fetchone()[
                0
            ],
            "sending",
        )
        queued = self.db.execute(
            "SELECT post FROM submissions WHERE arm=? ORDER BY post LIMIT 1",
            (pilot.ARM,),
        ).fetchone()[0]
        with self.db:
            self.db.execute(
                "UPDATE submissions SET stage='confirmed',note_id='123',receipt_digest=draft_digest WHERE post=?",
                (queued,),
            )
            self.db.execute(
                "INSERT INTO public_status_changes(note_id,rating,observed_at) VALUES('123','CRNH',?)",
                (self.now,),
            )
        self.assertTrue(pilot.stopped(self.db))
        self.assertFalse(list(pilot.pending(self.db, "model", self.now, compete.START)))
        with (
            patch.object(compete.time, "time", return_value=self.now),
            patch.object(compete, "submit_note") as send,
        ):
            compete.flush(self.db, self.log, "public")
            send.assert_not_called()
        self.assertEqual(
            self.db.execute(
                "SELECT count(*) FROM submissions WHERE stage='expired' AND arm=?",
                (pilot.ARM,),
            ).fetchone()[0],
            1,
        )
        with self.db:
            self.db.execute("DELETE FROM public_status_changes")
            self.db.execute(
                "UPDATE submissions SET stage='ready' WHERE stage='expired'"
            )
        with (
            patch.object(compete.time, "time", return_value=compete.START),
            patch.object(compete, "submit_note") as send,
        ):
            compete.flush(self.db, self.log, "public")
            send.assert_not_called()
        self.assertEqual(
            self.db.execute("SELECT stage FROM submissions WHERE post='99'").fetchone()[
                0
            ],
            "sending",
        )

    def test_private_score_text_preserves_first_exact_observation(self):
        pilot.capture(self.folder / "writer.db", "7", "Example", -0.13, self.now)
        pilot.capture(self.folder / "writer.db", "7", "Example", -0.04, self.now + 5)
        rows = self.db.execute(
            "select text,score,checked from public_precheck_texts"
        ).fetchall()
        self.assertEqual([tuple(r) for r in rows], [("Example", -0.13, self.now)])
