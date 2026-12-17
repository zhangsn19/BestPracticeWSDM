import json
import sqlite3
from contextlib import closing
import time
from argparse import Namespace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import compete
import evidence_retry
import public_corpus
import quality
import revision_pilot
import rsi
import rsi_feedback
from data_models import Media, Post, PostWithContext

URL = "https://fullfact.org/test/library/"
CLAIM = "The Riverbend Library opened its first branch in 2002."
CORRECTION = "The Riverbend archive records the first branch opening in 2001."


class CompetitionTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = rsi.connect(self.root / "test.db")
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        self.log = self.root / "events"
        self.args = Namespace(
            model="fullfact-local-v1",
            public_corpus=True,
            publish_when_admitted=True,
            log=self.log,
            posts=12,
            workers=2,
        )
        self.post = PostWithContext(
            post=Post(
                post_id="55",
                author_id="123",
                created_at=datetime.now(UTC),
                text=CLAIM,
                media=[],
            )
        )
        self.entry = {
            "url": URL,
            "published": self.post.post.created_at.date().isoformat(),
            "claim": CLAIM,
            "correction": CORRECTION,
        }

    @patch("compete.submit_note", return_value={"data": {"id": "12345"}})
    @patch("compete.assess")
    @patch("public_source_review.review_for_public_send", new=Mock(return_value="approved"))
    def test_public_revision_rechecks_only_free_visible_young_posts_once(
        self, assess, submit
    ):
        at = compete.START - 10000
        self.post.post.created_at = datetime.fromtimestamp(at, UTC)
        key = "public/" + self.args.model
        self.args.public_revision_inputs = {
            "55": ("older rejected wording", 1, "preserved_scope")
        }
        self.db.execute(
            "INSERT INTO public_feed_impressions VALUES('55',?,?,1)", (at, at)
        )
        self.db.execute("INSERT INTO public_attempts VALUES(0,'55',1)")
        self.db.execute("INSERT INTO work VALUES(?,'55',NULL)", (key,))
        self.db.execute(
            "INSERT INTO quality_assignments VALUES(1,'public','55','incumbent','skipped',?,1)",
            (at,),
        )
        with patch("compete.time.time", return_value=at + 1):
            compete.recheck_public_revision(self.db, self.args, [self.post])
            self.db.execute("DELETE FROM quality_assignments")
            compete.recheck_public_revision(self.db, self.args, [])
            assess.assert_not_called()
            note = compete.ProposedMisleadingNote(
                post_id="55",
                note_text=CORRECTION + " " + URL,
                misleading_tags=["factual_error"],
            )
            assess.return_value = compete.Draft("positive", note, 0.1, True)
            compete.recheck_public_revision(self.db, self.args, [self.post])
            compete.recheck_public_revision(self.db, self.args, [self.post])
            self.assertEqual(assess.call_count, 1)
            self.assertTrue(assess.call_args.kwargs["require_changed_text"])
            self.assertEqual(
                assess.call_args.kwargs["rejected"].note_text, "older rejected wording"
            )
            submit.assert_called_once_with(note, test_mode=False)
            row = self.db.execute(
                "SELECT stage,arm,note_id FROM submissions WHERE mode='public'"
            ).fetchone()
            self.assertEqual(
                tuple(row),
                ("confirmed", "public_revision_recheck/preserved_scope", "12345"),
            )
            before = compete.replay_recheck.public_revision_results(self.db)
            self.assertEqual(
                (before["attempted_posts"], before["without_exact_receipt_text"]),
                (1, 1),
            )
            self.db.execute(
                "UPDATE submissions SET receipt_digest=draft_digest,rating='CRH'"
            )
            after = compete.replay_recheck.public_revision_results(self.db)
            self.assertEqual(after["exact_text_current_status"], {"CRH": 1})
            self.db.execute("DELETE FROM submissions")
            compete.recheck_public_revision(self.db, self.args, [self.post])
            self.assertEqual(assess.call_count, 1)
            self.db.execute("DELETE FROM work WHERE mode<>?", (key,))
        with patch("compete.time.time", return_value=at + 8 * 3600):
            compete.recheck_public_revision(self.db, self.args, [self.post])
        self.assertEqual(assess.call_count, 1)

    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_eligible_page")
    @patch("compete.process")
    def test_large_qualification_page_drains_across_restart(self, process, feed, notes):
        self.args.public_corpus = self.args.publish_when_admitted = False
        self.args.model, self.args.posts, self.args.test_page_size = "fixture", 2, 100
        posts = [self.post.model_copy(deep=True) for _ in range(3)]
        for i, post in enumerate(posts):
            post.post.post_id = str(i)
        feed.return_value = posts, "next"
        skipped = compete.Draft("NO NOTE NEEDED")
        process.return_value = skipped, None, None, skipped
        compete.save(self.db, "cursor", "current")
        self.assertEqual(compete.batch(self.db, self.args), 5)
        self.assertEqual(compete.setting(self.db, "cursor"), "current")
        other = rsi.connect(self.root / "test.db")
        self.addCleanup(other.close)
        compete.batch(other, self.args)
        self.assertEqual(compete.setting(other, "cursor"), "next")
        self.assertEqual([item.args for item in feed.call_args_list], [(100, "current")]*2)
        self.assertEqual(sorted(c.args[0].post.post_id for c in process.call_args_list), ["0", "1", "2"])
        pages = [r for line in self.log.read_text().splitlines() if (r:=json.loads(line))["event"]=="test_page"]
        self.assertEqual([(r["processed"],r["repeat_page"]) for r in pages], [(2,True),(1,False)])

    def test_confirm_uses_fresh_posts_and_enters_next_generation(self):
        trial = rsi.policy(self.db, "fixture")
        for i in range(12):
            rsi.observe(self.db, trial, str(i), "nonpositive", "positive")
        self.assertEqual(rsi.advance(self.db, trial)["decision"], "confirm")
        trial = rsi.policy(self.db, "fixture")
        for i in range(12):
            rsi.observe(self.db, trial, str(i), "nonpositive", "positive")
        self.assertIsNone(rsi.advance(self.db, trial))
        rsi.observe(self.db, trial, "network", "error", "positive")
        for i in range(12, 36):
            rsi.observe(
                self.db,
                trial,
                str(i),
                "nonpositive",
                "positive" if i < 20 else "nonpositive",
            )
        self.assertEqual(rsi.advance(self.db, trial)["decision"], "quality")
        receipts = []
        grades = {
            "evaluation_outcome": [
                {"evaluator_type": kind, "evaluator_score_bucket": "High"}
                for kind in quality.REQUIRED
            ]
        }
        for arm in ("incumbent", "challenger"):
            for i in range(quality.TARGET):
                post = arm + str(i)
                self.db.execute(
                    "INSERT INTO quality_assignments VALUES(?,?,?,?,?,?,?)",
                    (trial.generation, "test", post, arm, "positive", time.time(), 1),
                )
                note_id = str(1000 + len(receipts))
                self.db.execute(
                    "INSERT INTO submissions(mode,post,generation,arm,stage,note_id,draft_digest) VALUES('test',?,?,?,'confirmed',?,?)",
                    (
                        post,
                        trial.generation,
                        arm,
                        note_id,
                        compete.sha256(post.encode()).hexdigest(),
                    ),
                )
                receipts.append(
                    {
                        "id": note_id,
                        "info": {"post_id": post, "text": post},
                        "test_result": grades,
                    }
                )
        with patch("compete.get_notes_written", return_value=receipts[:-1]):
            compete.sync(self.db, self.log, "test")
        compete.advance_quality(self.db, "fixture", "test", self.log)
        self.assertEqual(rsi.policy(self.db, "fixture").phase, "quality")
        self.db.execute("UPDATE quality_assignments SET at=?", (time.time(),))
        with patch("compete.get_notes_written", return_value=receipts):
            compete.sync(self.db, self.log, "test")
        compete.advance_quality(self.db, "fixture", "test", self.log)
        child = rsi.policy(
            self.db, "fixture", propose=lambda *args: "New research guidance"
        )
        self.assertEqual(child.incumbent, trial.challenger)
        self.assertNotEqual(child.generation, trial.generation)

    @patch("rsi.get_grok_search_json_response")
    def test_reflection_changes_only_retrieval_input_or_wording(self, generate):
        generate.return_value = {
            "instruction": "new instruction",
            "use_request_suggestions": True,
        }
        variant = rsi.reflect("existing instruction", [], {})
        self.assertEqual(rsi.research_settings(variant), ("existing instruction", True))
        generate.return_value = {
            "instruction": "new instruction",
            "use_request_suggestions": True,
        }
        self.assertEqual(
            rsi.research_settings(rsi.reflect(variant, [], {})),
            ("new instruction", True),
        )

    def test_tied_strategy_retains_incumbent_on_resume(self):
        trial = rsi.policy(self.db, "fixture")
        for i in range(12):
            rsi.observe(self.db, trial, str(i), "nonpositive", "nonpositive")
        self.assertEqual(rsi.advance(self.db, trial)["decision"], "retained")
        second = rsi.connect(self.root / "test.db")
        self.addCleanup(second.close)
        self.assertEqual(
            rsi.policy(second, "fixture", propose=lambda *args: "variant").incumbent, ""
        )

    @patch("compete.get_notes_written")
    def test_public_receipts_keep_first_observed_crh_across_rating_changes(self, fetch):
        def official_id(at):
            return str((int(at * 1000) - 1288834974657) << 22)

        at = compete.START + 10
        before = {
            "id": official_id(compete.START - 1),
            "info": {"post_id": "old", "rating_status": "CRH"},
        }
        scored = {
            "id": official_id(at),
            "info": {"post_id": "new"},
            "status": "needs_more_ratings",
            "scoring_status": {"has_access": False},
        }
        fetch.return_value = [before, scored]
        with patch("compete.time.time", return_value=at + 60):
            self.assertEqual(
                compete.sync(self.db, self.log, "public")["scoring_progress"][
                    "ever_observed_crh"
                ],
                0,
            )
        self.assertEqual(
            self.db.execute("SELECT rating FROM submissions WHERE mode='public' AND post='new'").fetchone()[0],
            "needs_more_ratings",
        )
        with patch("compete.time.time", return_value=at + 2 * 3600):
            scored["status"] = "currently_rated_helpful"
            compete.sync(self.db, self.log, "public")
        with patch("compete.time.time", return_value=at + 4 * 3600):
            scored["status"] = "CRNH"
            final = compete.sync(self.db, self.log, "public")
        self.assertEqual(final["scoring_window_ratings"], {"CRNH": 1})
        self.assertEqual(
            final["reader_feedback"]["scoring_window"]["notes_with_access"], 0
        )
        self.assertEqual(
            final["scoring_progress"],
            {
                "submitted": 1,
                "latest_known_crh": 0,
                "ever_observed_crh": 1,
                "median_hours_to_first_observed_crh": 2.0,
                "submissions_per_competition_week": {1: 1},
            },
        )
        with patch("compete.time.time", return_value=at + quality.PUBLIC_AGE + 1):
            scored["status"] = "NMR"
            young = compete.sync(self.db, self.log, "public")
            self.assertEqual(
                young["week_followup"]["scoring_window"]["seven_day_crh"]["submitted"],
                0,
            )
        with patch("compete.time.time", return_value=at + quality.PUBLIC_WEEK + 1):
            scored["status"] = "CRH"
            final = compete.sync(self.db, self.log, "public")
            scored["status"] = "CRNH"
            replay = compete.sync(self.db, self.log, "public")
        followup = final["week_followup"]["scoring_window"]
        self.assertEqual(followup, replay["week_followup"]["scoring_window"])
        self.assertEqual(followup["matched_72h_and_7d"], 1)
        self.assertEqual(
            followup["transitions"], [{"at_72h": "NMR", "at_7d": "CRH", "notes": 1}]
        )
        self.assertEqual(followup["seven_day_crh"]["rate"], 1)

    @patch("compete.get_notes_written")
    def test_public_history_keeps_transient_decisive_statuses_by_note_id(self, fetch):
        first = {"id": "101", "info": {"post_id": "shared"}, "status": "NMR"}
        other = {"id": "102", "info": {"post_id": "shared", "rating_status": "CRNH"}}
        fetch.return_value = [first, other, other]
        with patch("compete.time.time", return_value=100):
            compete.sync(self.db, self.log, "test")
            self.assertEqual(quality.public_status_history(self.db)["notes_with_known_observations"], 0)
            compete.sync(self.db, self.log, "public")
        for at, labels in ((110, ["CRNH", "CRH"]), (120, ["CRNH", "CRNH"]), (130, ["unknown"]),
                           (140, ["CRH"]), (150, ["NMR"]), (160, ["needs_more_ratings"])):
            fetch.return_value = [dict(first, status=label) for label in labels]
            with patch("compete.time.time", return_value=at):
                final = compete.sync(self.db, self.log, "public")
        # The historical denominator includes the author's other ID on the same post,
        # even when that ID disappears from the latest API result.
        self.assertEqual(final["observed_status_history"]["ever_observed_non_nmr"], 2)
        self.assertEqual(final["observed_status_history"]["ever_observed_crh"], 1)
        self.assertEqual(final["observed_status_history"]["ever_observed_crnh"], 2)
        reopened = rsi.connect(self.root / "test.db")
        self.addCleanup(reopened.close)
        compete.initialize(reopened)
        history = quality.public_status_history(reopened, include_notes=True)["histories_with_non_nmr"]
        self.assertEqual(history["101"], [
            {"rating": status, "observed_utc": datetime.fromtimestamp(at, UTC).isoformat()}
            for at, status in ((100, "NMR"), (120, "CRNH"), (140, "CRH"), (150, "NMR"))
        ])
        self.assertEqual([r["rating"] for r in history["102"]], ["CRNH"])

    def test_weekly_prize_activity_uses_six_separate_weeks_of_confirmed_formal_ids(self):
        start, end = compete.START, compete.END
        week = 7 * 86400
        def note_id(at, sequence=0):
            return str(((int(at * 1000) - 1288834974657) << 22) + sequence)
        def add(pid, official, mode="public", stage="confirmed"):
            self.db.execute("INSERT INTO submissions(mode,post,stage,note_id,at) VALUES(?,?,?,?,?)",
                            (mode,str(pid),stage,official,end))
        # Five full weeks plus excess notes in week one cannot meet six weekly targets.
        for i in range(6):
            for j in range(36 if i == 0 else (34 if i == 5 else 35)):
                add(f"{i}-{j}",note_id(start+i*week,j))
        for pid,t in (("early",start-.001),("late",end)):
            add(pid,note_id(t))
        add("dup",note_id(start+5*week))
        add("unconfirmed",note_id(start+5*week,101),stage="sending")
        add("qual",note_id(start+5*week,102),mode="test")
        add("missing",None)
        add("invalid","no-id")
        before=quality.weekly_prize_activity(self.db,start,end,start-1)
        self.assertTrue(all(w["period"]=="upcoming" and w["confirmed_public_notes"]==0 for w in before["weeks"]))
        current=quality.weekly_prize_activity(self.db,start,end,start+5*week+1)
        self.assertEqual(current["weeks_met"],5)
        self.assertEqual(current["weeks"][5]["notes_short_of_target"],1)
        self.assertEqual(current["weeks"][5]["period"],"current")
        self.assertFalse(current["requirement_met"])
        add("thirty-fifth",note_id(start+6*week-.001))
        closed=quality.weekly_prize_activity(self.db,start,end,end)
        self.assertEqual(closed["weeks_met"],6)
        self.assertTrue(closed["requirement_met"])
        self.assertTrue(all(w["period"]=="closed" for w in closed["weeks"]))
        self.assertEqual([w["confirmed_public_notes"] for w in closed["weeks"]],[36,35,35,35,35,35,0,0])

    @patch("compete.get_notes_written")
    def test_post_age_at_writing_compares_mature_public_receipts(self, fetch):
        now = compete.START + 10 * 86400
        mature = now - 73 * 3600
        cases = [
            ("1", mature, mature - 3599, "CRH"),
            ("2", mature, mature - 3600, "NMR"),
            ("3", mature, None, "NMR"),
            ("4", mature, mature - 4 * 3600, None),
            ("5", now - 60, now - 120, "CRH"),
        ]
        notes = []
        for post, at, created, status in cases:
            self.db.execute(
                "INSERT INTO submissions(mode,post,created,stage) VALUES('public',?,?,'sending')",
                (post, created),
            )
            note_id = str(((int(at * 1000) - 1288834974657) << 22) + int(post))
            notes.append({"id": note_id, "info": {"post_id": post, "rating_status": status}})
        fetch.return_value = notes
        self.db.executemany(
            "INSERT INTO public_feed_impressions VALUES(?,?,?,?)",
            [(pid, mature - 60, mature - 3660, count) for pid, count in (("1", 0), ("2", 10000), ("4", 100000))]
            + [("3", now, mature, 42)],  # Later snapshots cannot reconstruct pre-submission exposure.
        )
        with patch("compete.time.time", return_value=now):
            report = compete.sync(self.db, self.log, "public")
        groups = report["crh_by_post_age_at_writing"]
        self.assertEqual(groups["before_scoring"], {})
        self.assertEqual(groups["scoring_window"], {
            "under_1h": quality.rate([1]), "1_to_under_4h": quality.rate([0]),
            "unknown": quality.rate([0]), "4_to_under_8h": quality.rate([None]),
        })
        bands = report["crh_by_initial_impressions"]["scoring_window"]
        self.assertEqual({k: v["rating_counts"] for k, v in bands.items()}, {
            "under_10k": {"CRH": 1}, "10k_to_under_100k": {"NMR": 1},
            "100k_or_more": {"unknown": 1}, "unknown": {"NMR": 1},
        })
        self.assertEqual(bands["under_10k"]["median_post_age_hours_at_observation"], 1.0)
        self.assertEqual(bands["10k_to_under_100k"]["crh_per_observed_rating"], 0)
        self.assertIsNone(bands["100k_or_more"]["crh_per_observed_rating"])

    @patch("compete.get_notes_written")
    def test_public_yield_deduplicates_drafts_and_keeps_period_and_ratings(self, fetch):
        start = compete.START
        trial = rsi.policy(self.db, "fixture")
        skipped = compete.Draft("skipped")
        drafted = compete.Draft("DRAFT FAILED EVIDENCE CHECK", generated=True)

        def finish(at, post, draft):
            self.post.post.post_id = post
            with patch("compete.time.time", return_value=at):
                compete.remember(
                    self.db, "public", self.post, trial, (draft, None, None, skipped)
                )

        finish(start - 1, "early", drafted)
        finish(start, "helpful", skipped)
        finish(start + 1, "helpful", drafted)
        finish(start + 2, "helpful", skipped)
        finish(start + 2, "unrated", drafted)
        finish(start + 2, "no_note", skipped)
        for_rating = [
            ("early", "CRH"),
            ("helpful", "CURRENTLY_RATED_HELPFUL"),
            ("unrated", "NMR"),
        ]
        fetch.return_value = [
            {
                "id": str((int(start * 1000) + i - 1288834974657) << 22),
                "info": {"post_id": post, "rating_status": rating},
            }
            for i, (post, rating) in enumerate(for_rating, 1)
        ]
        with patch("compete.time.time", return_value=start + 4):
            report = compete.sync(self.db, self.log, "public")
            fetch.return_value[1]["info"]["rating_status"] = "CRNH"
            later = compete.sync(self.db, self.log, "public")
        periods = report["public_yield"]
        self.assertEqual(
            periods["before_scoring"]["crh_per_attempted_post"]["fraction_to_date"], 0
        )
        scoring = periods["scoring_window"]
        self.assertEqual(scoring["crh_per_attempted_post"]["fraction_to_date"], 1 / 3)
        self.assertEqual(scoring["crh_per_drafted_post"]["fraction_to_date"], 1 / 2)
        self.assertEqual(
            scoring["crh_per_confirmed_submission"]["fraction_to_date"], 1 / 2
        )
        self.assertEqual(scoring["latest_rating_counts"], {"CRH": 1, "NMR": 1})
        self.assertEqual(report["scoring_progress"]["latest_known_crh"], 2)
        self.assertEqual(
            later["public_yield"]["scoring_window"]["latest_rating_counts"],
            {"CRNH": 1, "NMR": 1},
        )

    def test_public_quality_trial_retains_zero_success_challenger_after_all_notes_resolve(
        self,
    ):
        model = "fixture"
        trial = rsi.policy(self.db, model, mode="public")
        generation = trial.generation
        self.db.execute(
            "UPDATE experiments SET phase='quality' WHERE generation=?", (generation,)
        )
        now = time.time()
        # Every precheck comparison favours the challenger.
        self.db.executemany(
            "INSERT INTO pairs(generation,phase,model,post,incumbent,challenger) VALUES(?,'confirm',?,?,'nonpositive','positive')",
            [(generation, model, str(i)) for i in range(8)],
        )
        receipts = []
        for i in range(2 * quality.TARGET):
            post = str(1000 + i)
            arm = "incumbent" if i < quality.TARGET else "challenger"
            note_id = str(((int((now - 73 * 3600) * 1000) - 1288834974657) << 22) + i)
            self.db.execute(
                "INSERT INTO quality_assignments(generation,mode,post,arm,at,generated) VALUES(?,'public',?,?,?,1)",
                (generation, post, arm, now - 73 * 3600),
            )
            self.db.execute(
                "INSERT INTO submissions(generation,mode,post,arm,stage,note_id,at,draft_digest) VALUES(?,'public',?,?,'confirmed',?,?,?)",
                (
                    generation,
                    post,
                    arm,
                    note_id,
                    now - 73 * 3600,
                    compete.sha256(post.encode()).hexdigest(),
                ),
            )
            receipts.append(
                {
                    "id": note_id,
                    "info": {"post_id": post, "text": post},
                    "status": "CRNH" if i == quality.TARGET else "NMR",
                }
            )
        with patch("compete.get_notes_written", return_value=receipts[:-1]):
            compete.sync(self.db, self.log, "public")
        compete.advance_quality(self.db, model, "public", self.log)
        self.assertEqual(rsi.latest_trial(self.db, model, "public").phase, "quality")
        pending = quality.summary(self.db, generation, "public")["challenger"]
        self.assertEqual(pending["pending_or_unknown"], 1)
        self.assertEqual(pending["ratings_at_72h"], {"CRNH": 1, "NMR": 6})
        with patch("compete.get_notes_written", return_value=receipts):
            compete.sync(self.db, self.log, "public")
        compete.advance_quality(self.db, model, "public", self.log)
        self.assertEqual(rsi.latest_trial(self.db, model, "public").phase, "retained")
        result = json.loads(
            self.db.execute(
                "SELECT report FROM quality_reports WHERE generation=? AND mode='public'",
                (generation,),
            ).fetchone()[0]
        )
        self.assertEqual(result["incumbent"]["ratings_at_72h"], {"NMR": 8})
        self.assertEqual(result["challenger"]["ratings_at_72h"], {"NMR": 7, "CRNH": 1})
        self.assertEqual(result["challenger"]["successful"], 0)

    @patch("compete.get_notes_written")
    def test_trial_grades_require_same_receipt_text_id_arm_and_age(self, notes):
        now = time.time()
        trial = rsi.policy(self.db, "fixture", mode="public")
        digest = compete.sha256(b"submitted wording").hexdigest()
        note_id = str((int((now - 73 * 3600) * 1000) - 1288834974657) << 22)
        self.db.execute(
            "INSERT INTO quality_assignments(generation,mode,post,arm) VALUES(?,'public','p','challenger')",
            (trial.generation,),
        )
        self.db.execute(
            """INSERT INTO submissions(generation,mode,post,arm,stage,at,draft_digest)
                           VALUES(?,'public','p','challenger_revision','sending',?,?)""",
            (trial.generation, now, digest),
        )

        def sync(text, label, nid=note_id, at=now):
            notes.return_value = [
                {"id": nid, "status": label, "info": {"post_id": "p", "text": text}}
            ]
            with patch("compete.time.time", return_value=at):
                return compete.sync(self.db, self.log, "public")[
                    "receipt_text_attribution"
                ]

        def grade():
            return quality.summary(self.db, trial.generation, "public")["challenger"]

        self.assertEqual(
            sync("other wording", "CRH", str(int(note_id) + 1))[
                "unlinked_unconfirmed_receipts"
            ],
            1,
        )
        self.assertEqual(
            tuple(self.db.execute("SELECT stage,note_id FROM submissions").fetchone()),
            ("sending", None),
        )
        # Confirm the local write at its original age. This exact text alone supplies no mature grade.
        sync("submitted wording", "NMR", at=now - 4 * 3600)
        for wrong_text in (None, "other wording"):
            sync(wrong_text, "CRH")
        sync("submitted wording", "CRH", str(int(note_id) + 2))
        self.assertEqual((grade()["submitted"], grade()["pending_or_unknown"]), (1, 1))
        sync("submitted wording", "CRH", at=now + 12 * 3600)
        self.assertEqual(grade()["resolved"], 0)
        sync("submitted wording", "CRNH")
        sync("submitted wording", "CRH")
        self.assertEqual(grade()["ratings_at_72h"], {"CRNH": 1})
        self.assertEqual(grade()["successful"],0)
        self.db.execute("UPDATE submissions SET arm='incumbent'")
        self.assertEqual((grade()["assigned"],grade()["reserved"]),(1,0))

    def test_recover_legacy_assigned_draft_only_from_its_unique_verified_decision_and_note_id(
        self,
    ):
        trial = rsi.policy(self.db, "fixture")
        generation = trial.generation
        for post in ("ok", "ambiguous", "wrong_id", "other_policy", "wrong_stage"):
            self.db.execute(
                "INSERT INTO quality_assignments(generation,mode,post,arm) VALUES(?,'test',?,'challenger')",
                (generation, post),
            )
            self.db.execute(
                """INSERT INTO submissions(mode,post,generation,arm,stage,note_id,policy_id,receipt_digest)
                               VALUES('test',?,?,'challenger_revision','confirmed','42','policy','receipt')""",
                (post, generation),
            )
        events = [
            {
                "event": "batch",
                "generation": generation,
                "phase": "quality",
                "mode": "test",
            }
        ]
        for post in ("ok", "ambiguous", "wrong_id", "other_policy", "wrong_stage"):
            base = {"mode": "test", "post_id": post}
            draft = dict(
                base,
                event="draft_attempt",
                stage="initial" if post == "wrong_stage" else "rewrite",
                policy_id="other" if post == "other_policy" else "policy",
                outcome="positive",
                verified=True,
                draft_hash="local",
            )
            events.append(draft)
            if post == "ambiguous":
                events.append(dict(draft, draft_hash="receipt"))
            events.extend(
                [
                    dict(
                        base,
                        event="decision",
                        outcome="positive",
                        generation=generation,
                    ),
                    dict(
                        base,
                        event="submitted",
                        generation=generation,
                        arm="challenger_revision",
                        note_id="43" if post == "wrong_id" else "42",
                    ),
                ]
            )
        self.assertEqual(quality.restore_trial_digests(self.db, events), 1)
        self.assertEqual(quality.restore_trial_digests(self.db, events), 0)
        restored = self.db.execute(
            "SELECT post,draft_digest FROM submissions WHERE draft_digest IS NOT NULL"
        ).fetchall()
        self.assertEqual([tuple(r) for r in restored], [("ok", "local")])
        self.assertEqual(
            quality.summary(self.db, generation, "test")["challenger"]["resolved"], 0
        )

    def test_research_trial_resumes_and_preserves_prior_policy(self):
        media_id = '{"instruction": "", "use_request_suggestions": false, "use_attached_media": true}'
        first = rsi.policy(self.db, "fixture", compare_media=True)
        self.assertEqual(first.challenger, media_id)
        resume = rsi.policy(
            self.db, "fixture", compare_media=True, compare_research=True
        )
        self.assertEqual(first, resume)
        self.db.execute("UPDATE experiments SET phase='promoted'")
        second = rsi.policy(
            self.db, "fixture", compare_media=True, compare_research=True
        )
        self.assertEqual(second.incumbent, media_id)
        treatment = rsi.ResearchStrategy.decode(second.challenger)
        self.assertEqual(
            treatment,
            rsi.ResearchStrategy("", use_attached_media=True, separate_research=True),
        )
        self.assertEqual(rsi.ResearchStrategy.decode(media_id).encode(), media_id)
        self.assertEqual(
            rsi.ResearchStrategy.decode("legacy hint"),
            rsi.ResearchStrategy("legacy hint"),
        )

    @patch("rsi_feedback.get_grok_search_json_response")
    def test_feedback_design_links_exact_draft_to_official_receipt(self, design):
        trial = rsi.policy(self.db, "fixture")
        note = public_corpus.match(self.post, [self.entry])
        other_note = note.model_copy(update={"note_text": "Unselected wording."})
        approved = compete.Draft("positive", note, 0.4)
        other = compete.Draft("positive", other_note, 0.2)
        compete.remember(
            self.db,
            "test",
            self.post,
            trial,
            (approved, other, "incumbent", approved),
            learn=True,
        )
        self.db.execute("UPDATE submissions SET stage='confirmed'")
        self.db.execute("INSERT INTO official_quality VALUES('test','55',1,NULL,0)")
        cases = rsi_feedback.examples(self.db, "fixture", "test")
        self.assertEqual(
            [(c["draft"], c["three_high"]) for c in cases], [(note.note_text, 1)]
        )
        # An alternate version on the same post never inherits the accepted version's grade.
        self.db.execute("DELETE FROM learning_examples WHERE selected=1")
        self.assertIsNone(
            rsi_feedback.examples(self.db, "fixture", "test")[0]["three_high"]
        )
        self.assertEqual(rsi_feedback.examples(self.db, "fixture", "public"), [])
        self.db.execute("UPDATE experiments SET phase='retained'")
        proposal = {
            "dimension": "search_recipe",
            "change": "Locate the dated agenda.",
            "hypothesis": "A dated agenda can resolve timeline errors.",
        }
        design.side_effect = [
            {"items": [{"index": 0, "category": "background_or_agreement"}]},
            proposal,
        ]
        next_trial = rsi.policy(self.db, "fixture", learning_mode="test")
        proposed = rsi.ResearchStrategy.decode(next_trial.challenger)
        self.assertEqual(
            proposed, rsi.ResearchStrategy("", search_recipe="Locate the dated agenda.")
        )
        blind_prompt, design_prompt = [call.args[0] for call in design.call_args_list]
        self.assertIn(other_note.note_text, blind_prompt)
        self.assertNotIn("three_high", blind_prompt)
        self.assertNotIn("x_score", blind_prompt)
        self.assertNotIn(other_note.note_text, design_prompt)
        path = self.root / "skill" / "feedback.md"
        rsi_feedback.write_skill_memory(
            path, self.db, "fixture", rsi.report(self.db), "test", {}
        )
        self.assertIn(proposal["hypothesis"], path.read_text())
        self.assertNotIn(other_note.note_text, path.read_text())
        self.assertEqual(
            rsi.policy(self.db, "fixture", learning_mode="test"), next_trial
        )
        self.assertEqual(design.call_count, 2)

    @patch("compete.get_notes_written")
    def test_receipt_text_controls_draft_grade_through_partial_sync(self, receipts):
        trial = rsi.policy(self.db, "fixture")
        draft = compete.Draft("positive", public_corpus.match(self.post, [self.entry]), 0.5)
        compete.remember(self.db, "test", self.post, trial, (draft, None, "incumbent", draft), learn=True)
        self.db.execute("UPDATE submissions SET note_id='12345',stage='confirmed'")
        grades = {"evaluation_outcome": [
            {"evaluator_type": kind, "evaluator_score_bucket": "High"} for kind in quality.REQUIRED
        ]}
        wrong = {"id": "12345", "info": {"post_id": "55", "text": "Different text."}, "test_result": grades}
        partial = {"id": "12345", "info": {"post_id": "55"}, "test_result": grades}
        unrelated = {"id": "12346", "info": {"post_id": "55", "text": draft.note.note_text}}
        for response in ([wrong], [partial, unrelated]):
            receipts.return_value = response
            metrics = compete.sync(self.db, self.log, "test")
            self.assertIsNone(rsi_feedback.examples(self.db, "fixture", "test")[0]["three_high"])
            self.assertEqual(metrics["receipt_text_attribution"]["with_receipt_text"], 1)
        self.assertEqual(metrics["receipt_text_attribution"]["conflicting_note_ids_in_response"], 1)
        wrong["info"]["text"] = draft.note.note_text
        receipts.return_value = [wrong]
        compete.sync(self.db, self.log, "test")
        self.assertEqual(rsi_feedback.examples(self.db, "fixture", "test")[0]["three_high"], 1)

    def test_selected_revision_keeps_one_distinct_miss_after_sample_eviction(self):
        from hashlib import sha256

        trial = rsi.policy(self.db, "fixture")
        note = public_corpus.match(self.post, [self.entry])
        miss = compete.Draft("nonpositive", note, -0.3)
        winning = note.model_copy(update={"note_text": "Revised supported wording."})
        chosen = compete.Draft("positive", winning, 0.5)
        rsi_feedback.remember_examples(self.db, "test", self.post, trial,
                                       (miss, None, "incumbent_revision", chosen))
        self.db.execute("DELETE FROM learning_examples")
        self.assertEqual(
            tuple(self.db.execute("SELECT post,winner_digest,draft,score FROM revision_misses").fetchone()),
            (self.post.post.post_id, sha256(winning.note_text.encode()).hexdigest(), note.note_text, -0.3),
        )

    def test_local_corpus_rejects_unmatched_context(self):
        corpus = [self.entry]
        self.assertIsNotNone(public_corpus.match(self.post, corpus))
        for text in (
            CLAIM + " This is false.",
            "Did " + CLAIM + "?",
            "It is untrue that " + CLAIM,
        ):
            self.post.post.text = text
            self.assertIsNone(public_corpus.match(self.post, corpus))
        self.post.post.text = "Breaking: " + CLAIM
        self.assertIsNone(public_corpus.match(self.post, corpus))
        self.assertIsNotNone(
            public_corpus.match(self.post, corpus, public_corpus.NEWS_PREFIX)
        )
        self.post.quoted_post = self.post.post
        self.assertIsNone(
            public_corpus.match(self.post, corpus, public_corpus.NEWS_PREFIX)
        )

    @patch("cnapi.get_api_eligible_posts._fetch_posts_eligible_for_notes")
    def test_admission_probe_accepts_empty_public_feed_but_rejects_error(self, fetch):
        for response in ({}, {"errors": [{"title": "Forbidden"}], "data": []}):
            fetch.return_value = response
            with self.assertRaises(ValueError):
                compete.get_public_page(12)
        fetch.return_value = {"meta": {"result_count": 0}}
        self.assertEqual(compete.get_public_page(12), ([], None))

    @patch("compete.get_notes_written")
    def test_public_mode_reconciles_last_test_grade_after_a_temporary_failure(self, notes):
        self.db.execute("INSERT INTO submissions(mode,post,stage,note_id) VALUES('test','1','confirmed','123')")
        row = {"id": "123", "info": {"post_id": "1"}}
        graded = dict(row, test_result={"evaluation_outcome": [
            {"evaluator_type": k, "evaluator_score_bucket": "High"} for k in quality.REQUIRED
        ]})
        notes.side_effect = [RuntimeError("HTTP 403"), [row], [graded]]
        for at in [10000, 10001, 13600, 14500, 15500]:
            with patch("compete.time.time", return_value=at):
                compete.reconcile_last_test_receipts(self.db, self.log)
        self.assertTrue(compete.setting(self.db, "test_closeout_complete"))
        self.assertEqual(notes.call_count, 3)
        self.assertTrue(all(call.kwargs["test_mode"] for call in notes.call_args_list))
        self.assertEqual(self.db.execute("SELECT value FROM official_quality").fetchone()[0], 1)

    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_eligible_page", return_value=([], None))
    @patch("compete.get_public_page")
    @patch("compete.assess")
    @patch("compete.submit_note", return_value={"data": {"id": "12345"}})
    @patch("public_source_review.review_for_public_send", new=Mock(return_value="approved"))
    def test_admission_automatically_publishes_before_scoring_and_survives_restart(
        self, submit, assess, public, test_page, notes
    ):
        self.args.public_corpus = False
        self.args.model = "fixture"
        before = compete.START - 86400
        self.post.post.created_at = datetime.fromtimestamp(before, UTC)
        newer = self.post.model_copy(deep=True)
        newer.post.post_id = "new"
        newer.post.impression_count = 1234
        later_snapshot = newer.model_copy(deep=True)
        later_snapshot.post.impression_count = 5678
        newest = self.post.model_copy(deep=True)
        newest.post.post_id = "next"
        stale = self.post.model_copy(deep=True)
        stale.post.post_id = "stale"
        stale.post.created_at = datetime.fromtimestamp(before - 9 * 3600, UTC)
        note = public_corpus.match(
            self.post,
            [dict(self.entry, published=self.post.post.created_at.date().isoformat())],
        )
        def passing_draft(post, *args, **kwargs):
            return compete.Draft(
                "positive", note.model_copy(update={"post_id": post.post.post_id}), 0.5, True
            )

        assess.side_effect = passing_draft
        submit.side_effect = [{"data": {"id": str(n)}} for n in (12345, 12346)]
        public.side_effect = [
            RuntimeError("HTTP 403"),
            ([self.post], None),
            ([newer, self.post, stale], None),
            ([newest, later_snapshot], None),
            ([newest, later_snapshot], None),
        ]
        with patch("compete.time.time", return_value=before):
            compete.batch(self.db, self.args)
            self.assertFalse(compete.setting(self.db, "admitted"))
            submit.assert_not_called()
        with patch("compete.time.time", return_value=before + 301):
            self.assertEqual(compete.batch(self.db, self.args), 30)
            self.assertTrue(compete.setting(self.db, "admitted"))
            submit.assert_not_called()
            reopened = rsi.connect(self.root / "test.db")
            self.addCleanup(reopened.close)
            compete.batch(reopened, self.args)
            compete.batch(reopened, self.args)
            compete.batch(reopened, self.args)
        self.assertEqual(
            [(call.args[0].post_id, call.kwargs["test_mode"]) for call in submit.call_args_list],
            [("new", False), ("next", False)],
        )
        self.assertEqual(test_page.call_count, 1)
        self.assertEqual(dict(reopened.execute("SELECT post,impressions FROM public_feed_impressions")),
                         {"new": 1234, "next": None})
        self.assertEqual(
            [tuple(row) for row in reopened.execute(
                "SELECT mode,stage,note_id FROM submissions ORDER BY note_id"
            )],
            [("public", "confirmed", str(n)) for n in (12345, 12346)],
        )

    @patch("compete.get_notes_written", side_effect=TimeoutError)
    @patch("compete.get_public_page")
    def test_head_survives_receipt_failure_and_recovers_young_post_after_restart(
        self, feed, receipts
    ):
        now = compete.START - 86400
        self.args.public_page_size = self.args.posts

        def item(pid, age):
            context = self.post.model_copy(deep=True)
            context.post.post_id = pid
            context.post.created_at = datetime.fromtimestamp(now - age, UTC)
            return context

        baseline, previous, waiting, young, expired = (
            item("baseline", 300),
            item("previous", 29000),
            item("waiting", 100),
            item("young", 8 * 3600 - 20),
            item("expired", 8 * 3600),
        )
        compete.save(self.db, "admitted", True)
        compete.save(self.db, "public_scan_size", self.args.posts)
        self.db.execute("INSERT INTO work VALUES('public','baseline',NULL)")
        feed.side_effect = [
            ([baseline, previous, waiting, young], None),
            ([baseline, previous, expired], "next"),
            ([waiting, young], None),
        ]
        with (
            patch("compete.time.time", return_value=now),
            self.assertRaises(TimeoutError),
        ):
            compete.batch(self.db, self.args)
        reopened = rsi.connect(self.root / "test.db")
        self.addCleanup(reopened.close)
        self.assertEqual(
            set(
                dict(
                    reopened.execute("SELECT post,seen_at FROM public_feed_impressions")
                )
            ),
            {"waiting", "young"},
        )
        with patch("compete.time.time", return_value=now + 30):
            mode, posts, _ = compete.fetch(reopened, self.args)
            self.assertEqual(mode, "public")
            self.assertEqual(
                [p.post.post_id for p in posts],
                ["baseline", "previous", "expired", "waiting"],
            )
            report = compete.public_intake(reopened, 0, compete.START, now + 30)
        self.assertEqual(
            (
                report["head_age_audit_since"],
                report["overage_on_audit_start_page"],
                report["first_recorded_overage_after_audit_start"],
            ),
            (now, 1, 1),
        )
        self.assertEqual(
            (
                report["fresh_arrivals_seen"],
                report["aged_out_without_completed_attempt"],
            ),
            (2, 1),
        )
        self.assertEqual(receipts.call_count, 1)

    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_public_page")
    @patch("compete.assess", return_value=compete.Draft("NO NOTE NEEDED"))
    def test_public_scan_can_be_wider_than_research_budget(self, assess, feed, receipts):
        del assess, receipts
        self.args.public_corpus = False
        self.args.model = "fixture"
        self.args.posts = 1
        self.args.public_page_size = 4
        now = compete.START - 86400
        def post(pid):
            p = self.post.model_copy(deep=True)
            p.post.post_id = pid
            p.post.created_at = datetime.fromtimestamp(now - 60, UTC)
            return p
        old, a, b, c, d, unseen_tail = map(post, ("old", "a", "b", "c", "d", "tail"))
        feed.side_effect = [(page,None) for page in [[old], [old,a,b,c], [d,c,b], [d,b], [old,a,b,c,d,unseen_tail]]]
        for step, expected in enumerate([set(), {"a"}, {"a","c"}, {"a","c","b"}, {"a","c","b","d"}]):
            if step == 4:
                self.args.public_page_size = 6
            with patch("compete.time.time", return_value=now + 30*step):
                wait = compete.batch(self.db,self.args)
            if step in (1, 2, 3):
                self.assertEqual(wait,5)
            processed = {row[0] for row in self.db.execute("SELECT post FROM public_attempts")}
            self.assertEqual(processed, expected)
        self.assertEqual([call.args[0] for call in feed.call_args_list], [4,4,4,4,6])
        baseline = {p for (p,) in self.db.execute("SELECT post FROM work WHERE mode='public'")}
        self.assertEqual(baseline, {"old","tail"})

    @patch("compete.get_notes_written",return_value=[])
    @patch("compete.get_public_page")
    @patch("compete.assess",return_value=compete.Draft("NO NOTE NEEDED"))
    def test_revalidate_only_previously_seen_deferred_posts_beyond_first_public_page(self, assess, feed, receipts):
        self.args.public_corpus=False
        self.args.posts, self.args.public_page_size = 1, 3
        now = self.post.post.created_at.timestamp()
        def post(pid):
            p = self.post.model_copy(deep=True)
            p.post.post_id = pid
            return p
        baseline, a, b, c, d, e, historical = map(post, ("initial","a","b","c","d","e","historical"))
        feed.side_effect = [
            ([baseline], "baseline-next"), ([a,b,c], "2"), ([d,e], "2"),
            ([historical,b,b], "3"), ([historical], "3"),
        ]
        for i in range(3):
            with patch("compete.time.time", return_value=now+30*i):
                compete.batch(self.db,self.args)
        self.assertEqual(list(dict.fromkeys(c.args[0].post.post_id for c in assess.call_args_list)),["a","b"])
        self.assertEqual([c.args for c in feed.call_args_list], [(3,),(3,),(3,),(3,"2"),(3,"3")])
        report = compete.public_intake(self.db,0,compete.END,now+70)
        self.assertEqual((report["fresh_arrivals_seen"],report["with_completed_attempt"],
                          report["under_8h_without_completed_attempt"]), (5,2,3))
        self.assertEqual(compete.public_intake(self.db,0,compete.END,now+8*3600)["aged_out_without_completed_attempt"],3)
        traces=[json.loads(s) for s in self.log.read_text().splitlines()]
        lookup=next(r for r in traces if r["event"]=="public_deferred_lookup")
        self.assertEqual((lookup["pending_off_head"],lookup["found_still_listed"],lookup["page_requests"]),(2,1,2))

    @patch("compete.get_public_page",side_effect=RuntimeError("X returned HTTP 429"))
    def test_optional_backlog_lookup_error_preserves_head_and_backs_off(self, feed):
        now=self.post.post.created_at.timestamp()
        self.db.execute("INSERT INTO public_feed_impressions VALUES('missing',?,?,NULL)",(now,now))
        with patch("compete.time.time",return_value=now):
            for _ in range(2):
                self.assertEqual(compete.recover_deferred_public_posts(self.db,self.args,[self.post],"more",100),[self.post])
        self.assertEqual(compete.setting(self.db,"next_public_backlog_scan"),now+900)
        feed.assert_called_once()

    def test_qualification_timing_separates_the_eight_hour_boundary_and_missing_times(self):
        created = compete.START
        pid = str((int(created*1000)-1288834974657) << 22)
        self.db.executemany("INSERT INTO submissions(mode,post,stage,note_id,at,created) VALUES('test',?,'confirmed','1',?,?)",
                            [(pid,created+8*3600,None),("young",created+8*3600-1,created),("bad",created,None)])
        self.db.execute("INSERT INTO official_quality VALUES('test','young',1,'high',0)")
        result=quality.test_submission_age(self.db)
        self.assertEqual(result["post_time_sources"],{"post_snowflake":1,"post_created_at":1,"unavailable":1})
        self.assertEqual(result["three_high_by_age"]["under_8h"]["successful"],1)
        self.assertEqual(result["three_high_by_age"]["8h_to_under_24h"]["pending_or_unknown"],1)
        self.assertEqual(result["three_high_by_age"]["unknown"]["submitted"],1)

    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_public_page")
    @patch("compete.assess")
    @patch("compete.submit_note")
    @patch("public_source_review.review_for_public_send", new=Mock(return_value="approved"))
    def test_public_shadow_restarts_qualification_trial_and_can_publish_immediately(
        self, submit, assess, feed, notes
    ):
        self.args.model, self.args.public_corpus = "fixture", False
        old = rsi.policy(self.db, "fixture", first="qualification candidate")
        self.db.execute("UPDATE experiments SET phase='quality',incumbent='serving writer'")
        self.db.execute("INSERT INTO pairs VALUES('fixture','prior',?,'confirm','skipped','positive')",
                        (old.generation,))
        fresh = self.post.model_copy(deep=True)
        fresh.post.post_id = "fresh"
        next_post = fresh.model_copy(deep=True)
        next_post.post.post_id = "next"
        feed.side_effect = [([self.post], None), ([fresh], None), ([next_post, fresh], None)]
        note = public_corpus.match(self.post, [self.entry])
        at_shadow_start = {}
        def result(post, log, hint, **kw):
            pid = post.post.post_id
            if hint == "qualification candidate":
                with closing(sqlite3.connect(self.root / "test.db")) as reader, reader:
                    at_shadow_start[pid] = (
                        reader.execute("SELECT note_id FROM submissions WHERE mode='public' AND post=?", (pid,)).fetchone(),
                        reader.execute("SELECT challenger FROM pairs WHERE model='fixture' AND post=?", (pid,)).fetchone(),
                    )
                if pid == "next":
                    raise TimeoutError("shadow interrupted")
            if post.post.post_id == "fresh" and hint == "serving writer":
                return compete.Draft("NO NOTE NEEDED")
            return compete.Draft("positive", note.model_copy(update={"post_id": post.post.post_id}), 0.5, True)
        assess.side_effect = result
        submit.return_value = {"data": {"id": "12002"}}
        compete.batch(self.db, self.args)
        compete.batch(self.db, self.args)
        submit.assert_not_called()
        restarted = rsi.connect(self.root / "test.db")
        self.addCleanup(restarted.close)
        compete.batch(restarted, self.args)
        submit.assert_called_once()
        self.assertFalse(submit.call_args.kwargs["test_mode"])
        self.assertEqual(submit.call_args.args[0].post_id, "next")
        self.assertEqual(at_shadow_start, {
            "fresh": (None, ("shadow_pending",)),
            "next": (("12002",), ("shadow_pending",)),
        })
        self.assertEqual(
            tuple(restarted.execute("SELECT drafted FROM public_attempts WHERE post='fresh'").fetchone()), (1,)
        )
        live = rsi.latest_trial(restarted, "fixture", "public")
        self.assertEqual((live.incumbent,live.challenger,live.phase),
                         ("serving writer","qualification candidate","screen"))
        self.assertNotEqual(old.generation, live.generation)
        self.assertEqual(len(rsi.observations(restarted, live.generation, "screen")), 2)
        stats = rsi.tally(rsi.observations(restarted, live.generation, "screen"))
        self.assertEqual((stats["comparable"], stats["errors"], stats["unobserved_shadows"]), (1, 1, 0))
        self.assertEqual(len(rsi.observations(restarted, live.generation, "confirm")), 0)
        self.assertEqual(rsi.latest_trial(restarted, "fixture", "test").phase, "quality")
        self.assertEqual(rsi.experiment_history(restarted, "fixture","public")[0]["confirmation"]["comparable"],0)

    def test_interrupted_shadow_preserves_serving_attempt_and_period(self):
        trial = rsi.policy(self.db, "fixture", mode="public")
        skipped = compete.Draft("skipped")
        result = (skipped, None, None, skipped)
        with patch("compete.time.time", return_value=compete.START - 1):
            window = compete.remember(self.db, "public", self.post, trial, result, shadow_pending=True)
        reopened = rsi.connect(self.root / "test.db")
        self.addCleanup(reopened.close)
        stats = rsi.tally(rsi.observations(reopened, trial.generation, trial.phase))
        self.assertEqual((stats["comparable"], stats["errors"], stats["unobserved_shadows"]), (0, 0, 1))
        with patch("compete.time.time", return_value=compete.START + 1):
            compete.finish_public_shadow(reopened, trial, self.post, result,
                                         compete.Draft("nonpositive", generated=True), window, False)
        self.assertEqual([tuple(r) for r in reopened.execute("SELECT window_start,drafted FROM public_attempts")],
                         [(0, 1)])
        self.assertEqual(reopened.execute("SELECT count(*) FROM submissions").fetchone()[0], 0)

    def test_legacy_mixed_experiment_can_seed_public_without_using_its_results(self):
        import sqlite3
        path = self.root / "old.db"
        with closing(sqlite3.connect(path)) as old, old:
            old.executescript("""
                CREATE TABLE experiments (generation INTEGER PRIMARY KEY,model TEXT,parent INTEGER,incumbent TEXT,challenger TEXT,phase TEXT);
                INSERT INTO experiments VALUES(1,'fixture',NULL,'old','winner','promoted');
                CREATE TABLE quality_reports(generation INTEGER,mode TEXT,report TEXT,PRIMARY KEY(generation,mode));
                INSERT INTO quality_reports VALUES(1,'public','{}');
            """)
            self.assertEqual(rsi.latest_trial(old, "fixture").serving_policy, "winner")
        upgraded = rsi.connect(path)
        self.addCleanup(upgraded.close)
        self.assertEqual(rsi.latest_trial(upgraded,"fixture","legacy").generation, 1)
        new = rsi.policy(upgraded,"fixture",mode="public")
        self.assertEqual((new.incumbent,new.phase), ("winner","screen"))
        self.assertEqual(rsi.policy(upgraded,"fixture",mode="public"),new)
        self.assertEqual(upgraded.execute("SELECT parent FROM experiments WHERE generation=?",(new.generation,)).fetchone()[0],1)
        self.assertEqual(rsi.experiment_history(upgraded,"fixture","public")[0]["official_quality_trials"],{})

    def test_test_feed_recovery_uses_only_untried_confirmed_policy(self):
        old = rsi.policy(self.db, "fixture")
        rsi.observe(self.db, old, "55", "nonpositive", "nonpositive")
        self.args.public_corpus = False
        self.args.learn_from_feedback = True
        self.args.model = "fixture"
        self.db.execute("INSERT INTO work VALUES('test/fixture','55',NULL)")
        self.db.execute("UPDATE experiments SET phase='retained'")
        new = rsi.policy(self.db, "fixture", propose=lambda *_: "different")
        self.assertIsNone(
            compete.recovery_batch(self.db, self.args, [self.post], "test")
        )

        self.db.execute(
            "UPDATE experiments SET phase='quality' WHERE generation=?",
            (new.generation,),
        )
        targets, key, trial = compete.recovery_batch(
            self.db, self.args, [self.post], "test"
        )
        self.assertEqual(
            (list(targets), trial.incumbent, trial.phase),
            (["55"], "different", "recovery"),
        )
        self.assertIsNone(
            compete.recovery_batch(self.db, self.args, [self.post], "public")
        )
        self.db.execute("INSERT INTO work VALUES(?,'55',NULL)", (key,))
        self.assertIsNone(
            compete.recovery_batch(self.db, self.args, [self.post], "test")
        )
        self.db.execute("DELETE FROM work WHERE mode=?", (key,))
        self.db.execute(
            "INSERT INTO submissions(mode,post,stage) VALUES('test','55','sending')"
        )
        self.assertIsNone(
            compete.recovery_batch(self.db, self.args, [self.post], "test")
        )

    def test_recovery_treats_current_unpaired_incumbent_as_unexposed(self):
        self.args.model, self.args.public_corpus, self.args.learn_from_feedback = (
            "fixture",
            False,
            True,
        )
        trial = rsi.policy(self.db, "fixture")
        self.db.execute("UPDATE experiments SET phase='quality'")
        self.db.execute("INSERT INTO work VALUES('test/fixture','55',NULL)")
        self.db.execute(
            "INSERT INTO qualification_history VALUES('55',?,'confirm','skipped')",
            (trial.generation,),
        )

        def recover():
            return compete.recovery_batch(self.db, self.args, [self.post], "test")

        targets, _, recovery = recover()
        self.assertEqual(list(targets), ["55"])
        self.assertEqual(recovery.incumbent, trial.challenger)
        rsi.observe(self.db, trial, "55", "nonpositive", "nonpositive")
        self.assertIsNone(recover())
        self.db.execute("DELETE FROM pairs")
        self.db.execute(
            "INSERT INTO quality_assignments(generation,mode,post,arm) VALUES(?,'test','55','incumbent')",
            (trial.generation,),
        )
        self.assertIsNone(recover())
        self.db.execute("DELETE FROM quality_assignments")
        self.db.execute(
            "INSERT INTO qualification_history VALUES('55',?,'recovery','skipped')",
            (trial.generation,),
        )
        self.assertIsNone(recover())

    @patch("rsi_feedback.diagnose", return_value=[])
    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.fetch")
    @patch("compete.submit_note", return_value={"data": {"id": "10101"}})
    @patch("compete.evaluate", return_value=0.7)
    @patch("compete.research_post_and_write_note")
    def test_failed_evidence_is_researched_once_and_reconciled_outside_trial(
        self, research, score, submit, fetch, notes, diagnose
    ):
        from data_models import NoteResult

        self.args.model, self.args.public_corpus, self.args.learn_from_feedback = (
            "fixture",
            False,
            True,
        )
        trial = rsi.policy(self.db, "fixture")
        self.db.execute("UPDATE experiments SET phase='quality'")
        old = "A historical draft which failed verification."
        note = public_corpus.match(self.post, [self.entry])
        failure = NoteResult(
            post=self.post, draft=old, refusal="DRAFT FAILED EVIDENCE CHECK"
        )
        research.return_value = failure
        rejected = compete.assess(self.post, self.log, mode="test")
        compete.remember(
            self.db,
            "test",
            self.post,
            trial,
            (rejected, None, None, rejected),
            learn=True,
        )
        # This case has already exhausted ordinary recovery.
        key = (
            "test/fixture/recovery/"
            + compete.sha256(trial.challenger.encode()).hexdigest()[:12]
        )
        self.db.execute("INSERT INTO work VALUES(?,'55',NULL)", (key,))
        self.db.execute(
            "INSERT INTO quality_assignments(generation,mode,post) VALUES(?,'test','55')",
            (trial.generation,),
        )
        self.assertIsNone(
            compete.recovery_batch(self.db, self.args, [self.post], "test")
        )
        self.assertIsNone(
            compete.recovery_batch(self.db, self.args, [self.post], "public")
        )
        self.db.execute("DELETE FROM quality_assignments")
        fetch.return_value = ("test", [self.post], None)
        research.return_value = NoteResult(post=self.post, note=note)
        compete.batch(self.db, self.args)
        self.assertIn(old, research.call_args.kwargs["research_hint"])
        score.assert_called_once_with(self.log, note)
        submit.assert_called_once_with(note, test_mode=True)
        self.assertEqual(
            evidence_retry.results(self.db)["official_three_high"][
                "pending_or_unknown"
            ],
            1,
        )
        self.db.execute("INSERT INTO official_quality VALUES('test','55',1,NULL,0)")
        report = evidence_retry.results(self.db)
        self.assertEqual(
            (
                report["attempted_posts"],
                report["drafted_posts"],
                report["official_three_high"]["successful"],
            ),
            (1, 1, 1),
        )
        evidence_retry.queue(self.db, "55", old)
        self.assertIsNone(
            self.db.execute(
                "SELECT draft FROM evidence_retries WHERE post='55'"
            ).fetchone()[0]
        )
        compete.batch(self.db, self.args)
        submit.assert_called_once()
        self.assertEqual(self.db.execute("SELECT count(*) FROM pairs").fetchone()[0], 0)
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM quality_assignments").fetchone()[0], 0
        )

    @patch("rsi_feedback.diagnose", return_value=[])
    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.fetch")
    @patch("compete.submit_note", return_value={"data": {"id": "10002"}})
    @patch("compete.evaluate", return_value=0.25)
    @patch("compete.research_post_and_write_note")
    def test_selected_revision_pilot_uses_held_arm_and_official_receipt(
        self, research, score, submit, fetch, notes, diagnose
    ):
        from data_models import NoteResult

        self.args.model, self.args.public_corpus, self.args.learn_from_feedback = "fixture", False, True
        trial = rsi.policy(self.db, "fixture")
        self.db.execute("UPDATE experiments SET phase='quality'")
        old = "A different verified, rejected wording. " + URL
        self.args.revision_pilot = revision_pilot.Pilot("preserved_scope", {"55"}, {"55": (old, -0.2)})
        note = public_corpus.match(self.post, [self.entry])
        self.db.execute("INSERT INTO work VALUES('test/fixture','55',NULL)")
        self.db.execute("INSERT INTO quality_assignments(generation,mode,post) VALUES(?,'test','55')",
                        (trial.generation,))
        self.assertIsNone(compete.recovery_batch(self.db, self.args, [self.post], "test"))
        self.db.execute("DELETE FROM quality_assignments")
        self.assertIsNone(compete.recovery_batch(self.db, self.args, [self.post], "public"))
        fetch.return_value = ("test", [self.post], None)
        research.return_value = NoteResult(post=self.post, note=note)
        compete.batch(self.db, self.args)
        first = revision_pilot.results(self.db)[0]
        self.assertEqual((first["assigned"], first["attempted"], first["drafted"], first["x_positive"],
                          first["in_prior_replay"], first["official_three_high"]["pending_or_unknown"]),
                         (1, 1, 1, 1, True, 1))
        self.assertEqual(research.call_args.kwargs["rejected"].note_text, old)
        hint = research.call_args.kwargs["revision_hint"]
        self.assertEqual(bool(hint), first["arm"] == "guided")
        score.assert_called_once()
        submit.assert_called_once_with(note, test_mode=True)
        self.db.execute("INSERT INTO official_quality VALUES('test','55',1,NULL,0)")
        self.assertEqual(revision_pilot.results(self.db)[0]["official_three_high"]["successful"], 1)
        self.assertIsNone(self.db.execute("SELECT draft FROM revision_pilot").fetchone()[0])
        compete.batch(self.db, self.args)
        submit.assert_called_once()
        self.assertEqual(self.db.execute("SELECT count(*) FROM pairs").fetchone()[0], 0)
        self.assertEqual(self.db.execute("SELECT count(*) FROM quality_assignments").fetchone()[0], 0)
        research.return_value = NoteResult(post=self.post, note=note)
        unchanged = compete.assess(self.post, self.log, rejected=note, require_changed_text=True)
        self.assertEqual(unchanged.outcome, "UNCHANGED REJECTED DRAFT")
        score.assert_called_once()

    def test_revision_pilot_original_survives_sample_eviction_and_restart(self):
        pilot = revision_pilot.Pilot("preserved_scope", {"55"}, {})
        trial = rsi.policy(self.db, "fixture")
        self.db.execute("INSERT INTO work VALUES('test/fixture','55',NULL)")
        self.db.execute("""INSERT INTO learning_examples(model,mode,post,digest,draft,score,positive)
            VALUES('fixture','test','55','original','Earlier exact wording',-1,0)""")
        revision_pilot.freeze_inputs(self.db, pilot, "fixture")
        with self.db:
            self.db.execute("DELETE FROM learning_examples")
        other = rsi.connect(self.root / "test.db")
        self.addCleanup(other.close)
        with other:
            other.execute("""INSERT INTO learning_examples(model,mode,post,digest,draft,score,positive)
                VALUES('fixture','test','55','newer','Later wording',-0.01,0)""")
        revision_pilot.freeze_inputs(other, pilot, "fixture")
        self.assertEqual(set(revision_pilot.targets(other, pilot, "fixture", trial.generation, [self.post])), {"55"})
        self.assertEqual(other.execute("SELECT draft FROM revision_pilot").fetchone()[0],"Earlier exact wording")
        self.assertEqual(other.execute("SELECT count(*) FROM revision_pilot_inputs").fetchone()[0],0)

    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_eligible_page")
    @patch("compete.submit_note", return_value={"data":{"id":"881"}})
    @patch("compete.evaluate", return_value=0.5)
    @patch("compete.research_post_and_write_note")
    def test_frozen_citation_scope_through_test_submission(self, research, evaluate, submit, feed, notes):
        from hashlib import sha256

        import revision_sources
        from data_models import NoteResult, ProposedMisleadingNote

        self.args.public_corpus = self.args.publish_when_admitted = False
        self.args.model, self.args.test_revision_sources = "fixture", True
        trial = rsi.policy(self.db, "fixture")
        source = "Earlier draft https://example.org/original"
        old_hash = sha256(source.encode()).hexdigest()
        for p in ("55","66","77"):
            self.db.execute("INSERT INTO work VALUES('test/fixture',?,NULL)",(p,))
            self.db.execute("""INSERT INTO learning_examples(model,mode,post,digest,draft,score,positive)
                               VALUES('fixture','test',?,?,?,-0.6,0)""",(p,old_hash,source))
        self.db.execute("INSERT INTO quality_assignments(generation,post,mode) VALUES(?,'77','test')",(trial.generation,))
        revision_sources.freeze(self.db, "fixture", self.log, [])
        revision_sources.freeze(self.db, "fixture", self.log, [])
        self.assertEqual(revision_sources.pending(self.db, "fixture"), {"55","66"})
        arms = dict(self.db.execute("SELECT arm,post FROM revision_pilot WHERE trait=?",(revision_sources.PHASE,)))
        self.assertEqual(set(arms), {"original","expand"})
        self.post.post.post_id = arms["expand"]
        feed.return_value = [self.post], None
        new = ProposedMisleadingNote(post_id=arms["expand"], note_text="New https://example.org/record", misleading_tags=[])
        research.return_value = NoteResult(note=new)
        compete.batch(self.db,self.args)
        self.assertEqual(research.call_args.kwargs["revision_source_scope"], "expand")
        evaluate.assert_called_once()
        submit.assert_called_once()
        self.db.execute("UPDATE submissions SET receipt_digest=draft_digest WHERE post=?", (arms["expand"],))
        self.db.execute("INSERT INTO official_quality VALUES('test',?,1,'three high',0)",(arms["expand"],))
        result=revision_sources.results(self.db,"fixture")["expand"]
        self.assertEqual(result["verified_with_new_url"], 1)
        self.assertEqual(result["official_three_high"]["successful"], 1)
        self.assertEqual(revision_sources.pending(self.db, "fixture"), {arms["original"]})

    def test_completed_revision_trial_releases_and_archives_captured_inputs(self):
        pilot = revision_pilot.Pilot("preserved_scope", set(), {})
        self.db.execute("INSERT INTO revision_pilot_inputs VALUES('fixture','preserved_scope','55','original',-1)")
        self.db.execute("INSERT INTO revision_pilot(model,trait,post,outcome) VALUES('fixture','preserved_scope','old','nonpositive')")
        with patch.object(revision_pilot, "LIMIT", 1):
            revision_pilot.freeze_inputs(self.db, pilot, "fixture")
            revision_pilot.freeze_inputs(self.db, pilot, "fixture")
        self.assertEqual(self.db.execute("SELECT count(*) FROM revision_pilot_inputs").fetchone()[0],0)
        self.assertEqual(self.db.execute("SELECT draft FROM revision_pilot_released_inputs").fetchone()[0],"original")

    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_eligible_page")
    @patch("compete.research_post_and_write_note")
    def test_frozen_qualification_batch_uses_post_budget_across_workers(self, research, feed, notes):
        import revision_sources
        from data_models import NoteResult

        self.args.public_corpus = self.args.publish_when_admitted = False
        self.args.model, self.args.test_revision_sources = "fixture", True
        self.args.posts, self.args.workers = 3, 1
        trial = rsi.policy(self.db, "fixture")
        self.db.execute("INSERT INTO revision_source_runs VALUES('fixture',?,'frozen')", (trial.generation,))
        posts = []
        for i in range(4):
            post = self.post.model_copy(deep=True)
            post.post.post_id = str(i)
            posts.append(post)
            self.db.execute("INSERT INTO work VALUES('test/fixture',?,NULL)",(str(i),))
            self.db.execute("INSERT INTO revision_pilot(model,trait,post,arm,draft) VALUES('fixture',?,?,'expand','old')",
                            (revision_sources.PHASE,str(i)))
            self.db.execute("INSERT INTO revision_source_inputs VALUES('fixture',?,-1,'[]',0,NULL)",(str(i),))
        feed.return_value = posts, "next"
        research.return_value = NoteResult(refusal="NO NOTE NEEDED")
        compete.batch(self.db,self.args)
        self.assertEqual(research.call_count,3)
        self.assertEqual(len(revision_sources.pending(self.db,"fixture")),1)

    def test_seed_only_failed_test_drafts_and_retry_transient_errors(self):
        sample = {
            "event": "decision",
            "post_id": "55",
            "draft": "unverified",
            "outcome": "DRAFT FAILED EVIDENCE CHECK",
        }
        self.log.write_text(
            "\n".join(
                json.dumps(e)
                for e in [
                    sample,
                    dict(sample, post_id="pub", mode="public"),
                    dict(sample, post_id="passed", outcome="model_pass"),
                ]
            )
            + "\n{"
        )
        evidence_retry.import_logs(self.db, [self.log, self.log])
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM evidence_retries").fetchone()[0], 1
        )
        self.db.execute("INSERT INTO work VALUES('test/fixture','55',NULL)")
        self.db.execute(
            "INSERT INTO work VALUES(?,'55',?)",
            (evidence_retry.WORK_KEY, time.time() + 90),
        )
        evidence_retry.finish(self.db, "55", compete.Draft("error"))
        self.assertFalse(evidence_retry.eligible(self.db, "fixture", 1, [self.post]))
        self.db.execute(
            "UPDATE work SET retry_at=0 WHERE mode=?", (evidence_retry.WORK_KEY,)
        )
        self.assertTrue(evidence_retry.eligible(self.db, "fixture", 1, [self.post]))
        evidence_retry.finish(
            self.db, "55", compete.Draft("nonpositive", generated=True)
        )
        evidence_retry.import_logs(self.db, [self.log])
        self.assertFalse(evidence_retry.eligible(self.db, "fixture", 1, [self.post]))

    def test_unpaired_completed_work_can_be_recovered_without_entering_quality_trial(
        self,
    ):
        self.args.model, self.args.public_corpus, self.args.learn_from_feedback = (
            "fixture",
            False,
            True,
        )
        initial = rsi.policy(self.db, "fixture")
        p = self.post.post.post_id
        self.db.execute("INSERT INTO work VALUES('test/fixture',?,NULL)", (p,))
        # Historical logs can contain interleaved experiment modes and a partially written final line.
        rows = [
            {
                "event": "batch",
                "generation": initial.generation,
                "phase": "screen",
                "mode": "test",
            },
            {
                "event": "decision",
                "post_id": p,
                "generation": initial.generation,
                "mode": "test",
                "outcome": "skipped",
            },
            {"event": "started", "model": "fixture"},
            {
                "event": "decision",
                "post_id": "stale",
                "generation": initial.generation,
                "mode": "test",
                "outcome": "skipped",
            },
            {
                "event": "batch",
                "generation": initial.generation,
                "phase": "quality",
                "mode": "public",
            },
            {
                "event": "decision",
                "post_id": "public",
                "generation": initial.generation,
                "mode": "public",
                "outcome": "skipped",
            },
        ]
        self.log.write_text("\n".join(map(json.dumps, rows)) + "\n{")
        compete.restore_qualification_history(self.db, self.log)
        compete.restore_qualification_history(self.db, self.log)
        self.assertEqual(
            [r[0] for r in self.db.execute("SELECT post FROM qualification_history")],
            [p],
        )
        self.db.execute("UPDATE experiments SET phase='retained'")
        current = rsi.policy(self.db, "fixture", propose=lambda *_: "new research")
        self.db.execute(
            "UPDATE experiments SET phase='quality' WHERE generation=?",
            (current.generation,),
        )
        targets, key, trial = compete.recovery_batch(
            self.db, self.args, [self.post], "test"
        )
        self.assertEqual(list(targets), [p])
        note = public_corpus.match(self.post, [self.entry])
        passed = compete.Draft("positive", note, 0.7, True)
        compete.remember(
            self.db, "test", self.post, trial, (passed, None, "incumbent", passed), key
        )
        self.db.execute("UPDATE submissions SET stage='confirmed'")
        self.db.execute("INSERT INTO official_quality VALUES('test',?,1,NULL,0)", (p,))
        (outcome,) = compete.recovery_results(self.db)
        self.assertEqual(
            (outcome["attempted_posts"], outcome["triple_high_posts"]), (1, 1)
        )
        self.assertIsNone(
            compete.recovery_batch(self.db, self.args, [self.post], "test")
        )
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM quality_assignments").fetchone()[0], 0
        )
        self.assertEqual(self.db.execute("SELECT count(*) FROM pairs").fetchone()[0], 0)

    @patch("compete.submit_note")
    def test_uncertain_write_reconciles_without_resend(self, submit):
        trial = rsi.policy(self.db, "fixture")
        draft = compete.Draft(
            "positive", public_corpus.match(self.post, [self.entry]), 0.5
        )
        compete.remember(
            self.db, "test", self.post, trial, (draft, None, "incumbent", draft)
        )
        submit.side_effect = TimeoutError()
        compete.flush(self.db, self.log, "test")
        compete.flush(self.db, self.log, "test")
        self.assertEqual(submit.call_count, 1)
        with patch(
            "compete.get_notes_written",
            return_value=[{"id": "12345", "info": {"post_id": "55"}}],
        ):
            compete.sync(self.db, self.log, "test")
        row = self.db.execute("SELECT stage,note_id FROM submissions").fetchone()
        self.assertEqual(tuple(row), ("confirmed", "12345"))

    @patch("compete.public_corpus.read_public")
    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_public_page", side_effect=RuntimeError("HTTP 403"))
    @patch("compete.get_eligible_page")
    @patch("compete.evaluate", return_value=0.5)
    @patch("compete.submit_note", return_value={"data": {"id": "23456"}})
    def test_local_worker_uses_only_public_feed_urls_and_one_test_submit(
        self, submit, score, feed, live, notes, download
    ):
        feed.return_value = ([self.post], None)
        data = {
            "@type": "ClaimReview",
            "url": URL,
            "datePublished": self.entry["published"],
            "reviewRating": {"alternateName": "False. " + CORRECTION},
            "claimReviewed": CLAIM,
        }
        download.side_effect = [
            f"<rss><channel><item><link>{URL}</link></item></channel></rss>".encode(),
            b"<urlset/>",
            f'<script type="application/ld+json">{json.dumps(data)}</script>'.encode(),
        ]
        with patch(
            "note_writer.llm_util._make_request",
            side_effect=AssertionError("unexpected model call"),
        ):
            compete.batch(self.db, self.args)
            compete.batch(self.db, self.args)
        self.assertEqual(
            [c.args[0] for c in download.call_args_list],
            [public_corpus.FEED, public_corpus.SITEMAP, URL],
        )
        self.assertTrue(submit.call_args.kwargs["test_mode"])
        self.assertEqual(submit.call_count, 1)
        self.assertEqual(score.call_count, 1)

    def test_public_sitemap_keeps_recent_publisher_articles(self):
        data = b"""<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
        <url><loc>https://fullfact.org/test/a/</loc><lastmod>2026-12-02</lastmod></url>
        <url><loc>https://fullfact.org/test/b/</loc><lastmod>2025-12-02</lastmod></url>
        <url><loc>https://external.test/a/b/</loc><lastmod>2026-12-02</lastmod></url>
        <url><loc>https://fullfact.org/latest/</loc><lastmod>2026-12-02</lastmod></url></urlset>"""
        self.assertEqual(
            public_corpus.archive_links(data, "2026-11-01"),
            [("2026-12-02", "https://fullfact.org/test/a/")],
        )

    @patch("compete.submit_note")
    def test_public_post_age_cap_expires_queue_and_rechecks_after_final_review(self, submit):
        now = time.time()
        compete.save(self.db, "public_max_post_age_hours", 4)
        note = public_corpus.match(self.post, [self.entry])
        for arm, seconds, pid in ((compete.public_quota.ARM, 4 * 3600, "old"),
                                  ("incumbent", 4 * 3600 + 1, "also_old"),
                                  (compete.public_quota.ARM, 4 * 3600 - 5, "55")):
            self.db.execute(
                """INSERT INTO submissions(mode,post,arm,stage,at,created,body)
                   VALUES('public',?,?,'ready',?,?,?)""",
                (pid, arm, now, now-seconds, note.model_copy(update={"post_id": pid}).model_dump_json()),
            )

        with patch("compete.time.time", return_value=now) as clock:
            def review(draft, hosts, audit):
                self.assertEqual(draft.post_id, "55")
                clock.return_value = now + 5
                return "approved"
            with patch("public_source_review.review_for_public_send", side_effect=review) as reviewer:
                compete.flush(self.db, self.log, "public")
                reviewer.assert_called_once()

        submit.assert_not_called()
        for row in self.db.execute("SELECT stage,send_attempted FROM submissions"):
            self.assertEqual(tuple(row), ("expired", 0))

    @patch("compete.submit_note")
    def test_public_quota_includes_unreconciled_writes(self, submit):
        now = time.time()
        self.db.executemany(
            "INSERT INTO submissions(mode,post,stage,at) VALUES('public',?,'sending',?)",
            [(str(i + 100), now) for i in range(65)],
        )
        trial = rsi.policy(self.db, "fixture")
        draft = compete.Draft(
            "positive", public_corpus.match(self.post, [self.entry]), 0.5
        )
        compete.remember(
            self.db, "public", self.post, trial, (draft, None, "incumbent", draft)
        )
        compete.flush(self.db, self.log, "public")
        submit.assert_not_called()

    @patch("compete.fetch")
    @patch("compete.sync")
    @patch("compete.assess", return_value=compete.Draft("NO NOTE NEEDED"))
    def test_media_trial_pairs_only_posts_with_usable_attachments(
        self, assess, sync, fetch
    ):
        photo_post = self.post.model_copy(deep=True)
        photo_post.post.post_id = "with_photo"
        photo_post.post.media = [
            Media(
                media_key="m", media_type="photo", url="https://pbs.twimg.com/media/m"
            )
        ]
        self.args.public_corpus = False
        self.args.compare_media = True
        self.args.model = "vision-fixture"
        fetch.return_value = ("test", [self.post, photo_post], None)
        compete.batch(self.db, self.args)
        self.assertEqual(assess.call_count, 3)
        self.assertEqual(
            [r[0] for r in self.db.execute("SELECT post FROM pairs")], ["with_photo"]
        )
        self.assertEqual(self.db.execute("SELECT count(*) FROM work").fetchone()[0], 2)
