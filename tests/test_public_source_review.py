from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import compete
import public_source_review as review
import rsi
from data_models import Post, PostWithContext, ProposedMisleadingNote
from draft import Draft


class SourceReviewTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.db = rsi.connect(self.folder / "writer.db")
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        self.now = compete.START - 86400
        self.args = SimpleNamespace(
            model="model", public_scope_publisher=[], log=self.folder / "log"
        )
        review.activate(self.db, "model", self.now)

    def insert(self, pid, age=3600, views=100_000, seen=None):
        post = PostWithContext(
            post=Post(
                post_id=pid,
                text="An example claim",
                author_id="123",
                media=[],
                created_at=datetime.fromtimestamp(self.now - age, UTC),
            )
        )
        parent = f"Earlier text {pid} https://example.org/article"
        digest = sha256(parent.encode()).hexdigest()
        with self.db:
            self.db.execute(
                "INSERT INTO public_feed_impressions VALUES(?,?,?,?)",
                (pid, self.now if seen is None else seen, self.now - age, views),
            )
            self.db.execute("INSERT INTO work VALUES('public/model',?,NULL)", (pid,))
            self.db.execute("INSERT INTO public_attempts VALUES(0,?,1)", (pid,))
            self.db.execute(
                """INSERT INTO learning_examples(model,mode,post,generation,draft,digest,score,positive)
                VALUES('model','public',?,12,?,?,-0.2,0)""",
                (pid, parent, digest),
            )
        return post

    def test_reservation_survives_restart_and_excludes_other_pending_work(self):
        for i in range(9):
            self.insert(str(i), views=100_000 if i == 1 else 50_000)
        self.db.execute(
            "INSERT INTO quality_assignments VALUES(12,'public','1','incumbent','skipped',0,1)"
        )
        self.db.execute(
            "INSERT INTO quality_assignments VALUES(12,'public','2','incumbent',NULL,0,0)"
        )
        self.db.execute(
            "INSERT INTO submissions(mode,post,stage) VALUES('public','3','sending')"
        )
        self.db.execute("UPDATE learning_examples SET digest='bad' WHERE post='4'")
        self.db.execute("""INSERT INTO public_evidence_retry(post,generation,initial,arm,enrolled,outcome)
                         VALUES('5',12,'nonpositive','repeat',0,'error')""")
        self.db.execute(
            "UPDATE public_feed_impressions SET created=? WHERE post='6'",
            (self.now - review.LIMIT,),
        )
        self.db.execute(
            "INSERT INTO public_reach_trials(post,model,generation,policy,at,arm) VALUES('7','model',12,'',0,'search')"
        )
        self.db.execute(
            "INSERT INTO public_shadow_rechecks(post,generation,initial,enrolled) VALUES('8',12,'nonpositive',0)"
        )
        self.db.commit()
        parents = review.candidates(self.db, "model", self.now)
        self.assertEqual(list(parents), ["1", "0"])
        arm = review.assign(self.db, "model", parents["1"], self.now, compete.START)
        self.assertNotEqual(
            review.assign(self.db, "model", parents["0"], self.now, compete.START), arm
        )
        with self.db:
            self.db.execute("DELETE FROM learning_examples")
        with rsi.connect(self.folder / "writer.db") as reopened:
            review.activate(reopened, "model", self.now + 200)
            restored = review.candidates(reopened, "model", self.now + 200)["1"]
            self.assertEqual(restored, parents["1"]._replace(arm=arm))
            self.assertEqual(
                review.assign(
                    reopened, "model", restored, self.now + 200, compete.START
                ),
                arm,
            )
            self.assertEqual(
                reopened.execute(
                    "SELECT count(*) FROM public_source_reviews"
                ).fetchone()[0],
                2,
            )

    def test_verification_requires_every_exact_page_and_the_verdict(self):
        post = self.insert("10")
        note = ProposedMisleadingNote(
            post_id="10",
            note_text="Details. https://example.org/a https://known.org/b",
            misleading_tags=["factual_error"],
        )

        def verify(*args, page_actions, **kwargs):
            page_actions.append("https://example.org/a#part")
            return bool(kwargs["source_records"])

        with patch.object(
            review,
            "direct_sources",
            return_value=([{"url": "https://known.org/b"}], ()),
        ) as fetch:
            with patch.object(review, "_verify_note", side_effect=verify):
                self.assertEqual(
                    review.verify_positive(post, note, {"known.org"}), "mixed"
                )
            self.assertEqual(fetch.call_args.args[1], ["https://known.org/b"])
            with patch.object(review, "_verify_note", return_value=True):
                self.assertIsNone(review.verify_positive(post, note, {"known.org"}))
        note.note_text = "Details. https://x.com/test/status/123456"
        with (
            patch.object(review, "direct_sources", return_value=None),
            patch.object(review, "_verify_note") as second,
        ):
            self.assertIsNone(review.verify_positive(post, note, set()))
            second.assert_not_called()

    def test_publish_once_then_attribute_landmarks_to_exact_identity(self):
        post = self.insert("10", seen=self.now - 10)
        nid = str((int(self.now * 1000) - 1288834974657) << 22)
        note = ProposedMisleadingNote(
            post_id="10",
            note_text="The record gives 2019. https://example.org/article",
            misleading_tags=["factual_error"],
        )
        assess = Mock(return_value=Draft("positive", note, 0.2, True))
        with (
            patch("compete.time.time", return_value=self.now),
            patch.object(review, "verify_positive", return_value="gateway_pages"),
            patch("compete.evaluate", return_value=0.12) as recheck,
            patch("compete.submit_note", return_value={"data": {"id": nid}}) as submit,
        ):
            self.assertEqual(
                compete.run_source_review(self.db, self.args, [], assess), 0
            )
            self.assertEqual(
                compete.run_source_review(self.db, self.args, [post], assess), 1
            )
            self.assertEqual(
                compete.run_source_review(self.db, self.args, [post], assess), 0
            )
            recheck.assert_called_once_with(self.args.log, note)
            self.assertEqual(submit.call_count, 1)
        row = self.db.execute("SELECT * FROM public_source_reviews").fetchone()
        self.assertEqual(
            (row["new_url"], row["first_score"], row["cohort"]),
            (0, 0.2, "already_seen"),
        )
        self.assertTrue(assess.call_args.kwargs["require_changed_text"])
        self.assertTrue(
            rsi.ResearchStrategy.decode(assess.call_args.args[2]).use_attached_media
        )

        def report(hours):
            return review.metrics(
                self.db, compete.START, compete.END, self.now + hours * 3600
            )[0]

        self.assertEqual(report(10)["pending_72h"], 1)
        digest = row["final_digest"]
        for hours in (72, 168):
            for wrong_id, wrong_pid, wrong_hash in (
                (nid, "11", digest),
                (nid, "10", "wrong"),
                ("222", "10", digest),
            ):
                self.db.execute(
                    "INSERT OR REPLACE INTO public_rating_receipts VALUES(?,?,?,?,?,?)",
                    (wrong_id, wrong_pid, wrong_hash, hours, "CRH", hours * 3600),
                )
        before = report(200)
        self.assertEqual((before["missing_72h"], before["missing_168h"]), (1, 1))
        for hours, status in ((72, "NMR"), (168, "CRH")):
            self.db.execute(
                "INSERT OR REPLACE INTO public_rating_receipts VALUES(?,?,?,?,?,?)",
                (nid, "10", digest, hours, status, hours * 3600),
            )
        final = report(200)
        self.assertEqual(
            (
                final["NMR_72h"],
                final["CRH_168h"],
                final["mature_drafted_168h"],
                final["confirmed"],
            ),
            (1, 1, 1, 1),
        )

    def test_old_original_changed_url_worsened_precheck_and_expiry(self):
        post = self.insert("10", age=review.LIMIT - 1)
        parent = review.candidates(self.db, "model", self.now)["10"]
        note = ProposedMisleadingNote(
            post_id="10",
            note_text="A factual correction. https://other.org/a",
            misleading_tags=["factual_error"],
        )
        draft = Draft("positive", note, 0.3, True)
        with patch.object(
            review, "verify_positive", return_value="gateway_pages"
        ) as verify:
            self.assertEqual(
                review.gate(post, parent, "original", draft, set(), Mock())[0].outcome,
                "INVALID REVISION",
            )
            verify.assert_not_called()
            decision, audit = review.gate(
                post, parent, "expand", draft, set(), lambda _: -0.5
            )
            self.assertEqual(
                (decision.outcome, audit), ("nonpositive", (0.3, True, "gateway_pages"))
            )
            with (
                patch(
                    "compete.time.time",
                    side_effect=[self.now, self.now, self.now + 2, self.now + 2],
                ),
                patch("compete.flush") as flush,
            ):
                compete.run_source_review(
                    self.db,
                    self.args,
                    [post],
                    Mock(return_value=Draft("NO NOTE NEEDED")),
                )
                flush.assert_not_called()
        self.assertEqual(
            self.db.execute("SELECT outcome FROM public_source_reviews").fetchone()[0],
            "expired",
        )
