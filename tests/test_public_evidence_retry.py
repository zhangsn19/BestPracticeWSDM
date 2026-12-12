import json
import sqlite3
import time
from argparse import Namespace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, call, patch

import compete
import public_evidence_retry as retry
import replay_fresh_revisions
import rsi
import rsi_feedback
from data_models import Post, PostWithContext, ProposedMisleadingNote


class PublicEvidenceRetryTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = rsi.connect(self.root / "writer.db")
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        self.args = Namespace(
            model="fixture",
            public_corpus=False,
            publish_when_admitted=True,
            workers=2,
            posts=2,
            public_evidence_retry=True,
            log=self.root / "events",
        )
        self.now = time.time()
        self.trial = rsi.policy(self.db, self.args.model, mode="public")

    def post(self, pid, age=3600):
        return PostWithContext(
            post=Post(
                post_id=pid,
                author_id="1",
                media=[],
                text="The reserve opened in 2010.",
                created_at=datetime.fromtimestamp(self.now - age, UTC),
            )
        )

    def note(self, pid):
        return ProposedMisleadingNote(
            post_id=pid,
            note_text="The public register dates the opening to 2011. https://example.org/register",
            misleading_tags=["factual_error"],
        )

    def seed(
        self,
        pid,
        original="DRAFT FAILED EVIDENCE CHECK",
        shadow="NO NOTE NEEDED",
        age=3600,
        trial=None,
    ):
        trial = trial or self.trial
        self.db.execute(
            "INSERT INTO public_feed_impressions VALUES(?,?,?,?)",
            (pid, self.now, self.now - age, 100),
        )
        self.db.execute("INSERT INTO public_attempts VALUES(0,?,1)", (pid,))
        rsi.observe(self.db, trial, pid, original, shadow)

    def test_scored_retry_retains_exact_parent_for_feedback(self):
        ids = ("231", "232", "233")
        for pid in ids:
            self.seed(pid)
        values = {"231": -0.5, "232": float("nan"), "233": -0.8}

        def assess(post, *_args, **_kwargs):
            pid = post.post.post_id
            note = self.note("wrong" if pid == "233" else pid)
            return compete.Draft("nonpositive", note, values[pid], generated=True)

        send = Mock()
        retry.run(
            self.db,
            "fixture",
            [self.post(p) for p in ids],
            len(ids),
            self.args.log,
            assess,
            send,
            compete.START,
            compete.END,
            learn=True,
        )
        rows = [
            tuple(r)
            for r in self.db.execute(
                "SELECT post,draft,digest,score,selected FROM learning_examples WHERE mode='public'"
            )
        ]
        draft = self.note("231").note_text
        self.assertEqual(
            rows, [("231", draft, sha256(draft.encode()).hexdigest(), -0.5, 0)]
        )
        send.assert_not_called()

    def test_replay_can_select_the_exact_rejected_rewrite_of_a_skipped_post(self):
        pid = "241"
        post = self.post(pid)
        original = self.note(pid)
        revised = original.model_copy(
            update={
                "note_text": "The 2011 register records the opening. https://example.org/register"
            }
        )
        assess = Mock(
            side_effect=[
                compete.Draft("nonpositive", original, -3),
                compete.Draft("nonpositive", revised, -1),
            ]
        )
        result = compete.process(
            post, self.args.log, self.trial, False, "public", assess_draft=assess
        )
        self.assertEqual(result[-1].outcome, "skipped")
        self.assertIsNone(result[-1].note)
        rsi_feedback.remember_examples(self.db, "public", post, self.trial, result)
        for p in (pid, "242"):
            self.db.execute(
                "INSERT INTO public_feed_impressions VALUES(?,?,?,100000)",
                (p, self.now, self.now - 3600),
            )
        events = [
            {
                "event": "draft_attempt",
                "mode": "public",
                "post_id": p,
                "outcome": "nonpositive",
                "verified": True,
                "draft_hash": sha256(n.note_text.encode()).hexdigest(),
                "score": s,
            }
            for p, n, s in (
                (pid, original, -3),
                (pid, revised, -1),
                ("242", original, -2),
            )
        ]
        plan = replay_fresh_revisions.freeze(self.db, events, {pid: post}, "fixture", 5)
        self.assertEqual(
            plan["coverage"]["high"],
            {
                "verified_without_positive": 2,
                "with_exact_scored_parent": 1,
                "with_parent_and_context": 1,
                "selected": 1,
            },
        )
        self.assertEqual(plan["rows"][0]["original"], revised.note_text)
        self.assertFalse(
            self.db.execute(
                "SELECT 1 FROM learning_examples WHERE selected=1"
            ).fetchone()
        )

    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_public_page")
    @patch("compete.submit_note")
    @patch("compete.assess")
    @patch("public_source_review.review_for_public_send", new=Mock(return_value="approved"))
    def test_public_batch_uses_remaining_slot_and_joins_exact_mature_receipt(
        self, assess, send, feed, notes
    ):
        self.args.public_evidence_retry = False
        self.args.public_reader_query_retry = True
        post = self.post("215")
        post.note_request_suggestions = [{"suggestion": "private clue"}]
        feed.side_effect = [([], None), ([post], None), ([post], None)]
        note = self.note("215")
        assess.side_effect = [
            compete.Draft(retry.OUTCOMES[0], generated=True),
            compete.Draft("skipped"),
            compete.Draft(
                "positive",
                note,
                0.2,
                generated=True,
                research_urls=("https://example.org/register#p1",),
            ),
        ]
        ident = str((int(self.now * 1000) - 1288834974657) << 22)
        send.return_value = {"data": {"id": ident}}
        compete.batch(self.db, self.args)
        compete.batch(self.db, self.args)
        self.assertEqual(assess.call_count, 3)
        self.assertTrue(
            assess.call_args.kwargs["trace_stage"].startswith(retry.TRIAL + "/")
        )
        send.assert_called_once_with(note, test_mode=False)
        self.assertIsNotNone(
            self.db.execute(
                "SELECT 1 FROM public_media_posts WHERE post='215'"
            ).fetchone()
        )
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM public_attempts").fetchone()[0], 1
        )
        self.assertEqual(
            tuple(self.db.execute("SELECT incumbent,challenger FROM pairs").fetchone()),
            (retry.OUTCOMES[0], "skipped"),
        )
        compete.batch(self.db, self.args)
        self.assertEqual(send.call_count, 1)
        status = {
            "id": ident,
            "info": {
                "post_id": "215",
                "text": "Other text",
                "rating_status": "CURRENTLY_RATED_HELPFUL",
            },
        }
        notes.return_value = [status]
        with patch("compete.time.time", return_value=self.now + 71 * 3600):
            early = compete.sync(self.db, self.args.log, "public")[
                "public_evidence_retry"
            ][0]
            self.assertEqual(early["awaiting_72h"], 1)
        with patch("compete.time.time", return_value=self.now + 73 * 3600):
            first = compete.sync(self.db, self.args.log, "public")[
                "public_evidence_retry"
            ][0]
            self.assertEqual(first["currently_crh"], 1)
            self.assertEqual(first["exact_crh_at_72h"]["pending_or_unknown"], 1)
            self.assertEqual(first["mature_unobserved"], 1)
            status["info"]["text"] = note.note_text
            status["info"]["rating_status"] = "NEEDS_MORE_RATINGS"
            matched = compete.sync(self.db, self.args.log, "public")[
                "public_evidence_retry"
            ][0]
        self.assertEqual(matched["exact_crh_at_72h"]["successful"], 0)
        self.assertEqual(matched["exact_nmr_at_72h"], 1)
        self.assertEqual(matched["mature_unobserved"], 0)
        self.assertEqual(matched["comparison"], "reader_query")
        self.assertEqual(matched["verified_citing_returned_url"], 1)
        self.assertEqual(matched["confirmed"], 1)
        with patch("compete.time.time", return_value=self.now + 80 * 3600):
            status["info"]["rating_status"] = "CURRENTLY_RATED_HELPFUL"
            later = compete.sync(self.db, self.args.log, "public")[
                "public_evidence_retry"
            ][0]
            self.assertEqual(later["currently_crh"], 1)
            self.assertEqual(later["exact_crh_at_72h"], matched["exact_crh_at_72h"])
        self.assertNotIn("private clue", self.args.log.read_text())

    def test_visible_reader_cohort_freezes_inputs_across_restart_and_backoff(self):
        ids = ("legacy", "11", "12", "13", "14", "offpage")
        for pid in ids:
            self.seed(pid)
        self.db.execute(
            """INSERT INTO public_evidence_retry(post,generation,initial,arm,enrolled,outcome)
               VALUES(?,?,?,'repeat',?,'NOT ENOUGH EVIDENCE')""",
            ("legacy", self.trial.generation, retry.OUTCOMES[0], self.now),
        )
        visible = [self.post(pid) for pid in ids[:-1]]
        for post in visible[:3]:
            post.note_request_suggestions = [
                {"suggestion": value}
                for value in ("", "private clue", "x" * 410, "date", "extra")
            ]
        assess, send = Mock(side_effect=ConnectionError), Mock()

        def run(db, page, limit, now):
            with patch("public_evidence_retry.time.time", return_value=now):
                retry.run(
                    db,
                    "fixture",
                    page,
                    limit,
                    self.args.log,
                    assess,
                    send,
                    compete.START,
                    compete.END,
                    reader_query=True,
                )

        run(self.db, visible, 0, self.now)
        assess.assert_not_called()
        assigned = dict(self.db.execute("SELECT post,arm FROM public_evidence_retry"))
        self.assertCountEqual([assigned["11"], assigned["12"]], retry.QUERY_ARMS)
        self.assertCountEqual([assigned["13"], assigned["14"]], retry.ORIGINAL_ARMS)
        self.assertEqual(assigned["legacy"], "repeat")
        self.assertNotIn("offpage", assigned)
        query_posts = visible[1:3]
        for post in query_posts:
            post.note_request_suggestions = []
        db = rsi.connect(self.root / "writer.db")
        self.addCleanup(db.close)
        compete.initialize(db)
        run(db, [], 2, self.now)
        assess.assert_not_called()
        run(db, query_posts, 2, self.now)
        run(db, query_posts, 2, self.now + 100)
        self.assertEqual(assess.call_count, 2)
        assess.side_effect = None
        assess.return_value = compete.Draft(
            "DRAFT FAILED EVIDENCE CHECK",
            generated=True,
            research_urls=("https://example.org/source",),
        )
        run(db, query_posts, 2, self.now + 901)
        run(db, query_posts, 2, self.now + 902)
        self.assertEqual(assess.call_count, 4)
        for attempt in assess.call_args_list:
            post, _, policy = attempt.args
            self.assertEqual(
                retry.reader_suggestions(post), ["private clue", "x" * 400, "date"]
            )
            strategy = rsi.ResearchStrategy.decode(policy)
            self.assertEqual(
                strategy.reader_query, assigned[post.post.post_id] == "reader_clues"
            )
            self.assertFalse(strategy.use_request_suggestions)
            self.assertEqual(strategy.search_recipe, retry.READER_QUERY_RECIPE)
        report = retry.results(db, compete.START, compete.END, self.now + 902)
        for group in (g for g in report if g["comparison"] == "reader_query"):
            self.assertEqual(group["returned_source"], 1)
            self.assertEqual(group["verified_citing_returned_url"], 0)
            self.assertEqual(group["known_72h_crh_yield"]["drafted"], 1)
        self.assertNotIn("private clue", json.dumps(report) + self.args.log.read_text())
        send.assert_not_called()

    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_public_page")
    @patch("compete.submit_note")
    @patch("compete.assess")
    @patch("public_source_review.review_for_public_send", new=Mock(return_value="approved"))
    def test_unpaired_gap_can_be_recovered_off_head_and_published_once(
        self, assess, send, feed, notes
    ):
        self.args.posts = self.args.workers = 1
        self.args.public_reader_query_retry = True
        media_policy = rsi.ResearchStrategy("", use_attached_media=True).encode()
        self.db.execute(
            "UPDATE experiments SET challenger=? WHERE generation=?",
            (media_policy, self.trial.generation),
        )
        post = self.post("217")
        post.note_request_suggestions = [{"suggestion": "archival date"}]
        unobserved = self.post("unknown")
        feed.side_effect = [
            ([], None),
            ([post], None),
            ([], "next"),
            ([unobserved, post], None),
            ([post], None),
        ]
        note = self.note("217")
        assess.side_effect = [
            compete.Draft(retry.OUTCOMES[1]),
            compete.Draft("positive", note, 0.2, True),
        ]
        send.return_value = {
            "data": {"id": str((int(self.now * 1000) - 1288834974657) << 22)}
        }
        compete.batch(self.db, self.args)
        compete.batch(self.db, self.args)
        self.assertEqual(assess.call_count, 1)
        self.assertFalse(self.db.execute("SELECT 1 FROM pairs").fetchone())
        row = self.db.execute(
            "SELECT serving_sample,outcome FROM public_evidence_retry"
        ).fetchone()
        self.assertEqual(tuple(row), ("unpaired", None))
        compete.batch(self.db, self.args)
        compete.batch(self.db, self.args)
        self.assertIn(call(1, "next"), feed.call_args_list)
        self.assertEqual(assess.call_count, 2)
        self.assertEqual(assess.call_args.args[0].post.post_id, "217")
        send.assert_called_once_with(note, test_mode=False)
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM public_feed_impressions").fetchone()[
                0
            ],
            1,
        )
        self.assertFalse(
            self.db.execute("SELECT 1 FROM quality_assignments").fetchone()
        )
        result = retry.results(self.db, compete.START, compete.END, self.now + 1)[0]
        self.assertEqual(
            (result["serving_sample"], result["comparison"], result["confirmed"]),
            ("unpaired", "reader_query", 1),
        )
        cohort = retry.coverage(self.db, compete.START, compete.END, self.now + 1)[0]
        self.assertEqual(
            (cohort["observed_gaps"], cohort["enrolled"], cohort["completed_research"]),
            (1, 1, 1),
        )

    def test_coverage_keeps_unassigned_gaps_and_isolates_quality_trials(self):
        self.now = compete.START - 3600
        for pid in ("ready", "off_page", "assigned", "old"):
            self.seed(pid, age=9 * 3600 if pid == "old" else 3600)
            self.db.execute("DELETE FROM pairs WHERE post=?", (pid,))
            self.db.execute(
                "INSERT INTO public_unpaired_gaps VALUES(?,?,?)",
                (self.trial.generation, pid, retry.OUTCOMES[0]),
            )
        self.seed("paired")
        self.db.execute(
            "INSERT INTO quality_assignments(generation,mode,post,arm) VALUES(?,'public','assigned','challenger')",
            (self.trial.generation,),
        )
        retry.enroll(
            self.db,
            "fixture",
            self.now,
            {pid: self.post(pid) for pid in ("ready", "assigned", "old", "paired")},
        )
        self.assertCountEqual(
            [r[0] for r in self.db.execute("SELECT post FROM public_evidence_retry")],
            ["ready", "paired"],
        )
        rows = {
            g["serving_sample"]: g
            for g in retry.coverage(self.db, compete.START, compete.END, self.now)
        }
        self.assertEqual(rows["paired"]["enrolled"], 1)
        self.assertEqual(
            rows["unpaired"],
            {
                "first_seen_period": "before_scoring",
                "serving_sample": "unpaired",
                "observed_gaps": 4,
                "enrolled": 1,
                "still_young_unassigned": 1,
                "expired_before_enrollment": 1,
                "otherwise_assigned_or_submitted": 1,
                "completed_research": 0,
            },
        )
        self.db.execute(
            "UPDATE public_evidence_retry SET outcome='error',retry_at=? WHERE post='ready'",
            (self.now + 900,),
        )
        self.assertEqual(
            [
                r[0]
                for r in retry.pending(self.db, "fixture", self.now)
                if r[3] == "unpaired"
            ],
            ["off_page"],
        )

    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_public_page")
    @patch("compete.submit_note")
    @patch("compete.assess")
    @patch("public_source_review.review_for_public_send", new=Mock(return_value="approved"))
    def test_reproduce_positive_shadow_after_gap_retry_without_using_shadow_text(
        self, assess, send, feed, notes
    ):
        self.args.public_shadow_recheck = True
        post = self.post("221")
        original = self.note("221")
        fresh = original.model_copy(
            update={
                "note_text": "A new result from the register. https://example.org/new"
            }
        )
        feed.side_effect = [([], None), ([post], None), ([post], None), ([post], None)]
        assess.side_effect = [
            compete.Draft(retry.OUTCOMES[0], generated=True),
            compete.Draft("positive", original, 0.6, True),
            compete.Draft(retry.OUTCOMES[1]),
            compete.Draft("positive", fresh, 0.1, True),
        ]
        ident = str((int(self.now * 1000) - 1288834974657) << 22)
        send.return_value = {"data": {"id": ident}}
        compete.batch(self.db, self.args)
        compete.batch(self.db, self.args)
        send.assert_not_called()
        self.assertEqual(assess.call_count, 3)
        compete.batch(self.db, self.args)
        compete.batch(self.db, self.args)
        send.assert_called_once_with(fresh, test_mode=False)
        self.assertEqual(assess.call_count, 4)
        self.assertEqual(
            assess.call_args.args, (post, self.args.log, self.trial.challenger)
        )
        self.assertEqual(
            assess.call_args.kwargs,
            {"mode": "public", "trace_stage": retry.TRIAL + "/" + retry.SHADOW_RECHECK},
        )
        self.assertEqual(
            tuple(self.db.execute("SELECT incumbent,challenger FROM pairs").fetchone()),
            (retry.OUTCOMES[0], "positive"),
        )
        self.assertEqual(
            self.db.execute("SELECT outcome FROM public_evidence_retry").fetchone()[0],
            retry.OUTCOMES[1],
        )
        self.assertFalse(
            self.db.execute("SELECT 1 FROM quality_assignments").fetchone()
        )
        receipt = {
            "id": ident,
            "info": {"post_id": "221", "text": original.note_text},
            "status": "currently_rated_helpful",
        }
        notes.return_value = [receipt]
        with patch("compete.time.time", return_value=self.now + 73 * 3600):

            def summary():
                return next(
                    g
                    for g in compete.sync(self.db, self.args.log, "public")[
                        "public_evidence_retry"
                    ]
                    if g["comparison"] == "shadow_reproduction"
                )

            row = summary()
            self.assertEqual(
                (
                    row["assigned"],
                    row["drafted"],
                    row["confirmed"],
                    row["exact_crh_at_72h"]["resolved"],
                ),
                (1, 1, 1, 0),
            )
            receipt["info"]["text"] = fresh.note_text
            self.assertEqual(summary()["exact_crh_at_72h"]["successful"], 1)

    def test_shadow_selection_exclusions_and_error_retry_after_reopen(self):
        other = rsi.policy(self.db, "other", mode="public")
        cases = {
            "ok": {},
            "early": {"original": retry.OUTCOMES[0]},
            "expired": {"age": 8 * 3600},
            "no_note": {"original": "NO NOTE NEEDED"},
            "other_model": {"trial": other},
            "shadow_failed": {"shadow": "error"},
            "reserved": {},
            "sent": {},
            "pending_work": {},
        }
        for pid, overrides in cases.items():
            fields = {
                "original": "nonpositive",
                "shadow": "positive",
                "trial": self.trial,
                **overrides,
            }
            self.seed(pid, **fields)
            self.db.execute(
                "INSERT INTO work VALUES(?,?,?)",
                (
                    "public/" + fields["trial"].model,
                    pid,
                    self.now + 600 if pid == "pending_work" else None,
                ),
            )
        self.db.execute(
            "INSERT INTO quality_assignments(generation,mode,post,arm) VALUES(?,'public','reserved','challenger')",
            (self.trial.generation,),
        )
        self.db.execute(
            "INSERT INTO submissions(mode,post,stage) VALUES('public','sent','sending')"
        )
        retry.enroll_shadow_rechecks(self.db, "fixture", self.now)
        self.assertEqual(
            [r[0] for r in retry.pending_shadow_rechecks(self.db, "fixture", self.now)],
            ["ok"],
        )
        db = rsi.connect(self.root / "writer.db")
        self.addCleanup(db.close)
        compete.initialize(db)
        assess, flush = Mock(side_effect=TimeoutError), Mock()
        post = self.post("ok")

        def run(posts, limit, now):
            with patch("public_evidence_retry.time.time", return_value=now):
                retry.run(
                    db,
                    "fixture",
                    posts,
                    limit,
                    self.args.log,
                    assess,
                    flush,
                    compete.START,
                    compete.END,
                    recheck_shadows=True,
                )

        run([], 1, self.now)
        run([post], 0, self.now)
        assess.assert_not_called()
        run([post], 1, self.now)
        run([post], 1, self.now + 899)
        self.assertEqual(assess.call_count, 1)
        assess.side_effect = None
        assess.return_value = compete.Draft("nonpositive", self.note("ok"), 0.0, True)
        run([post], 1, self.now + 901)
        run([post], 1, self.now + 1802)
        self.assertEqual(assess.call_count, 2)
        flush.assert_not_called()
        self.assertEqual(
            tuple(
                db.execute(
                    "SELECT outcome,generated FROM public_shadow_rechecks WHERE post='ok'"
                ).fetchone()
            ),
            ("nonpositive", 1),
        )

    def test_ordinary_evidence_retry_has_priority_over_shadow_recheck(self):
        self.seed("gap", original=retry.OUTCOMES[1])
        self.seed("recheck", original="nonpositive", shadow="positive")
        self.db.execute("INSERT INTO work VALUES('public/fixture','recheck',NULL)")
        posts = [self.post("recheck"), self.post("gap")]
        assess = Mock(return_value=compete.Draft(retry.OUTCOMES[1]))
        flush = Mock()
        for expected in ("gap", "recheck"):
            retry.run(
                self.db,
                "fixture",
                posts,
                1,
                self.args.log,
                assess,
                flush,
                compete.START,
                compete.END,
                recheck_shadows=True,
            )
            self.assertEqual(assess.call_args.args[0].post.post_id, expected)
            if expected == "gap":
                self.assertEqual(
                    [
                        row[0]
                        for row in retry.pending_shadow_rechecks(
                            self.db, "fixture", self.now
                        )
                    ],
                    ["recheck"],
                )
        self.assertEqual(assess.call_count, 2)
        flush.assert_not_called()

    def test_old_assignments_keep_unmeasured_source_and_grade(self):
        with sqlite3.connect(":memory:") as db:
            db.execute("""CREATE TABLE public_evidence_retry(post TEXT PRIMARY KEY, generation INTEGER,
                       initial TEXT, arm TEXT, enrolled REAL, outcome TEXT, generated INTEGER, retry_at REAL)""")
            db.execute(
                "INSERT INTO public_evidence_retry VALUES('old',12,'initial','targeted',10,'positive',1,0)"
            )
            retry.initialize(db)
            retry.initialize(db)
            self.assertEqual(
                db.execute(
                    "SELECT arm,outcome,frozen_clues,returned_source,exact_rating_72h FROM public_evidence_retry"
                ).fetchone(),
                ("targeted", "positive", None, None, None),
            )

    def test_assignments_are_blind_balanced_and_disjoint_from_first_page_and_test(self):
        old = rsi.policy(self.db, "fixture", mode="test")
        for pid, original, shadow, age, trial in (
            ("11", retry.OUTCOMES[0], "positive", 300, self.trial),
            ("22", retry.OUTCOMES[0], "skipped", 300, self.trial),
            ("33", retry.OUTCOMES[1], "error", 300, self.trial),
            ("44", retry.OUTCOMES[1], "positive", 300, self.trial),
            ("55", "NO NOTE NEEDED", retry.OUTCOMES[0], 300, self.trial),
            ("66", retry.OUTCOMES[0], "skipped", 8 * 3600, self.trial),
            ("77", retry.OUTCOMES[0], "skipped", 300, old),
            ("88", retry.OUTCOMES[0], "skipped", 300, self.trial),
        ):
            self.seed(pid, original, shadow, age, trial)
        self.db.execute(
            "INSERT INTO submissions(mode,post,stage) VALUES('public','88','sending')"
        )
        self.db.execute("INSERT INTO work VALUES('public','baseline',NULL)")
        retry.enroll(self.db, "fixture", self.now)
        retry.enroll(self.db, "fixture", self.now)
        rows = self.db.execute(
            "SELECT initial,arm FROM public_evidence_retry"
        ).fetchall()
        self.assertCountEqual(
            [tuple(r) for r in rows],
            [(s, a) for s in retry.OUTCOMES for a in ("repeat", "targeted")],
        )
        assess, send = Mock(), Mock()
        retry.run(
            self.db,
            "fixture",
            [self.post("66"), self.post("baseline")],
            2,
            self.args.log,
            assess,
            send,
            compete.START,
            compete.END,
        )
        assess.assert_not_called()
        for arm in ("repeat", "targeted"):
            parent = rsi.ResearchStrategy(
                "Try public records", use_attached_media=True, open_citations=True
            )
            changed = rsi.ResearchStrategy.decode(
                retry.policy_for(parent.encode(), arm)
            )
            self.assertTrue(changed.open_citations and changed.use_attached_media)
            self.assertEqual(
                changed.instruction != parent.instruction, arm == "targeted"
            )

    def test_error_backoff_expiry_and_nonpositive_do_not_send(self):
        post = self.post("12")
        self.seed("12")
        assess, send = Mock(side_effect=ConnectionError), Mock()

        def run(now):
            with patch("public_evidence_retry.time.time", return_value=now):
                retry.run(
                    self.db,
                    "fixture",
                    [post],
                    1,
                    self.args.log,
                    assess,
                    send,
                    compete.START,
                    compete.END,
                )

        run(self.now)
        run(self.now + 1)
        self.assertEqual(assess.call_count, 1)
        assess.side_effect = None
        assess.return_value = compete.Draft("nonpositive", self.note("12"), -0.1, True)
        run(self.now + 901)
        run(self.now + 1000)
        self.assertEqual(assess.call_count, 2)
        self.seed("13")
        with patch(
            "public_evidence_retry.time.time",
            side_effect=[self.now, self.now + 8 * 3600],
        ):
            assess.return_value = compete.Draft("positive", self.note("13"), 0.1, True)
            retry.run(
                self.db,
                "fixture",
                [self.post("13")],
                1,
                self.args.log,
                assess,
                send,
                compete.START,
                compete.END,
            )
        self.assertEqual(
            self.db.execute(
                "SELECT outcome FROM public_evidence_retry WHERE post='13'"
            ).fetchone()[0],
            "expired",
        )
        send.assert_not_called()
