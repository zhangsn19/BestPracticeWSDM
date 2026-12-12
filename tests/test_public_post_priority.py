import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import compete
import public_fresh_reach as reach
import public_post_priority as priority
import public_quota
import public_type_shadow as type_shadow
import quality
import rsi
import rising_posts
from data_models import Post, PostWithContext, ProposedMisleadingNote


class PriorityTests(TestCase):
    def test_recent_growth_ranks_within_evidence_level_and_expired_queue_is_skipped(self):
        posts = [self.arrive(pid) for pid in ("flat", "growing", "weaker")]
        for item, count in zip(posts, [1000000, 5000, 2000]):
            item.post.created_at = datetime.fromtimestamp(self.now - 1800, UTC)
            item.post.impression_count = count
        rising_posts.observe(self.db, posts, self.now - 300)
        posts[1].post.impression_count += 3000
        posts[2].post.impression_count += 50000
        rising_posts.observe(self.db, posts, self.now)
        pace = rising_posts.measure(self.db, posts, self.now, 14400)
        with patch("public_quota.classify", return_value=[3, 3, 2]):
            ranked = public_quota.candidates(self.db, posts, "test", self.now, self.args.log, pace=pace)
        self.assertEqual([p.post.post_id for p in ranked], ["growing", "flat", "weaker"])
        compete.save(self.db, "public_max_post_age_hours", 4)
        self.db.execute("""INSERT INTO submissions(mode,post,stage,created,arm,at)
                           VALUES('public','old','ready',?,?,?)""",
                        (self.now - 14400, public_quota.ARM, self.now))
        with patch("compete.time.time", return_value=self.now), patch("compete.submit_note") as send:
            compete.flush(self.db, self.args.log, "public")
            send.assert_not_called()
        self.assertEqual(self.db.execute("SELECT stage FROM submissions WHERE post='old'").fetchone()[0], "expired")

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = rsi.connect(self.root / "test.db")
        self.addCleanup(self.db.close)
        compete.initialize(self.db)
        self.now = compete.START - 400000
        self.args = SimpleNamespace(model="test", log=self.root / "events")
        self.db.execute(
            "INSERT INTO experiments VALUES(1,'test',NULL,'','','screen','public')"
        )

    def arrive(self, pid, level=None):
        post = PostWithContext(
            post=Post(
                post_id=pid,
                author_id="n",
                text="original " + pid,
                media=[],
                created_at=datetime.fromtimestamp(self.now - 20, UTC),
            )
        )
        compete.capture_public_head(self.db, [post], self.now, priority_model="test")
        if level is not None:
            self.db.execute(
                "UPDATE public_post_priority SET level=? WHERE post=?", (level, pid)
            )
            self.db.execute("INSERT INTO work VALUES('public/test',?,NULL)", (pid,))
            self.db.execute(
                """INSERT INTO public_evidence_retry(post,generation,initial,arm,enrolled,outcome)
                VALUES(?,1,'NOT ENOUGH EVIDENCE','repeat',?,'nonpositive')""",
                (pid, self.now),
            )
        return post

    def test_quota_vote_trial_only_changes_marginal_evidence_ties_with_known_forecasts(self):
        fit = (public_quota.VOTE_TYPE_FIT, "test", "{}")
        ids = [str((int(self.now * 1000) - 1288834974657) * 2**22 + i) for i in range(5)]
        pool = [self.arrive(pid) for pid in ids]
        for i, (post, tag) in enumerate(zip(pool, ("event", "quantity", "no_claim", "rule", "media"))):
            pid = post.post.post_id
            self.db.execute("INSERT INTO public_quota_candidates(post,level) VALUES(?,?)", (pid, 2 if i==0 else 3))
            type_shadow.capture(self.db, post, fit)
            self.db.execute("UPDATE public_type_shadow SET tag=?,score=?,status='scored',judged=? WHERE post=?",
                            (tag, i/10, self.now, pid))
        # No-claim and future classification are ineligible. Slot 1 stays in place.
        self.db.execute("UPDATE public_type_shadow SET judged=? WHERE post=?", (self.now+2, ids[4]))
        with patch("public_quota.secrets.randbelow", return_value=1):
            chosen = public_quota.reserve_vote_slot(self.db, pool, 2, fit, self.now)
        self.assertEqual([p.post.post_id for p in chosen], [ids[0], ids[3]])
        self.assertEqual(public_quota.reserve_vote_slot(self.db, pool, 2, fit, self.now), pool[:2])
        trials = public_quota.vote_trial_feedback(self.db, compete.START, compete.END, self.now, {})
        self.assertEqual((trials[0]["assigned_slots"], trials[0]["confirmed_notes"]), (1,0))
        with self.db:
            self.db.execute("DELETE FROM public_quota_vote_trials")
            self.db.execute("UPDATE public_quota_candidates SET level=2 WHERE post=?", (ids[3],))
        self.assertEqual(public_quota.reserve_vote_slot(self.db, pool, 2, fit, self.now), pool[:2])
        self.assertEqual(self.db.execute("SELECT count(*) FROM public_quota_vote_trials").fetchone()[0],0)

    def test_quota_selection_requires_reader_verification_and_keeps_x_score(self):
        self.args.workers = 2
        self.args.public_quota_model = "other-model"
        posts = [self.arrive("a"), self.arrive("b")]
        def assess(post, *args, **kwargs):
            self.assertEqual((kwargs["research_model"], kwargs["verification_model"]), ("other-model", "other-model"))
            note = ProposedMisleadingNote(post_id=post.post.post_id, note_text="Correct year. https://example.org/record",
                                           misleading_tags=["outdated_information"])
            return compete.Draft("nonpositive", note, -0.2, generated=True)
        def review(post, note, hosts, *, model, audit):
            audit["relation"] = "direct_evidence" if post.post.post_id == "a" else "silence_only"
            self.assertEqual(model, "other-model")
            return "gateway_pages" if post.post.post_id == "a" else None
        with (patch("public_quota.time.time", return_value=self.now),
              patch("public_quota.quota", return_value={"can_write_notes":True,"remaining_quota":2}),
              patch("public_quota.classify", return_value=[2,3]),
              patch("public_quota.verify_positive", side_effect=review),
              patch("compete.flush") as publish):
            self.assertEqual(public_quota.step(self.db,self.args,posts,assess,compete.remember,publish,compete.END,2),2)
            self.assertEqual(public_quota.step(self.db,self.args,posts,assess,compete.remember,publish,compete.END,2),0)
            publish.assert_called_once()
        rows=list(self.db.execute("SELECT post,score,verified FROM public_quota_candidates ORDER BY post"))
        self.assertEqual([tuple(row) for row in rows],[("a",-0.2,"gateway_pages"),("b",-0.2,None)])
        self.assertEqual(tuple(self.db.execute("SELECT post,arm,stage FROM submissions").fetchone()),("a",public_quota.ARM,"ready"))

    def test_quota_feedback_counts_unique_posts_and_exact_age_matched_notes(self):
        def identifier(stamp):
            return str((int(stamp * 1000) - 1288834974657) << 22)

        start = compete.START
        original, note = identifier(start - 3600), identifier(start + 60)
        other = identifier(start - 7200)
        self.db.executemany(
            "INSERT INTO public_quota_candidates(post,level,attempts,drafted,score) VALUES(?,3,?,?,?)",
            [(original, 3, 1, -0.5), (other, 1, 1, None)],
        )
        self.db.executemany(
            """INSERT INTO submissions(mode,post,stage,arm,note_id,draft_digest)
               VALUES('public',?,'confirmed',?,?,'sent')""",
            [(original, public_quota.ARM, note), (other, "incumbent", identifier(start + 90))],
        )
        self.db.executemany(
            "INSERT INTO public_rating_receipts VALUES(?,?,?,?,?,?)",
            [(note, original, "sent", 72, "CRH", 73 * 3600),
             (note, original, "other text", 168, "CRH", 169 * 3600)],
        )

        def snapshot(hours):
            return public_quota.feedback(self.db, start, compete.END, start + 60 + hours * 3600)

        young = snapshot(24)
        funnel, = young["by_original_period_and_rank"]
        self.assertEqual(funnel["original_period"], "before_scoring")
        self.assertEqual((funnel["researched_posts"], funnel["research_attempts"]), (2, 4))
        self.assertEqual((funnel["drafted_posts"], funnel["confirmed_notes"]), (2, 1))
        self.assertEqual(young["submitted_by_precheck"][0]["not_yet_due"], 1)
        self.assertEqual(snapshot(72)["submitted_by_precheck"][0]["window_open"], 1)
        self.assertEqual(snapshot(73)["full_followup_by_rank"][0]["pending_full_followup"], 2)
        mature = snapshot(220)
        early, week = mature["submitted_by_precheck"]
        self.assertEqual((early["submission_period"], early["precheck"], early["CRH"]),
                         ("scoring_window", "nonpositive", 1))
        self.assertEqual(week["missing"], 1)
        policy_early, policy_week = mature["submitted_by_writing_policy"]
        self.assertEqual((policy_early["confirmed_notes"], policy_early["unmatched_receipt_text"]), (1, 1))
        self.assertEqual(policy_week["missing"], 1)
        self.db.execute("UPDATE submissions SET policy_id='reviewed',receipt_digest=draft_digest WHERE post=?", (original,))
        by_policy = snapshot(181)["submitted_by_writing_policy"][0]
        self.assertEqual((by_policy["policy_id"], by_policy["CRH"], by_policy["confirmed_notes"]), ("reviewed", 1, 1))
        full = mature["full_followup_by_rank"][0]
        self.assertEqual((full["researched_posts"], full["no_confirmed_note"], full["CRH"]), (2, 1, 1))

    def test_research_replaces_only_eligible_expired_drafts_after_fresh_verification(self):
        born = self.now - 9 * 3600
        first = (int(born * 1000) - 1288834974657) << 22
        rows = [
            ("expired", "challenger", 0, None), ("expired", "incumbent", 0, None),
            ("ready", "incumbent", 0, None), ("sending", "incumbent", 0, None),
            ("confirmed", "incumbent", 0, "999"), ("rejected", "incumbent", 0, None),
            ("expired", public_quota.PILOT_ARM, 0, None), ("expired", public_quota.ARM, 0, None),
            ("expired", "incumbent", self.now + 60, None), ("expired", "incumbent", 0, "998"),
        ]
        posts = []
        for i, (stage, arm, retry_at, nid) in enumerate(rows):
            post = self.arrive(str(first + i))
            post.post.created_at = datetime.fromtimestamp(born, UTC)
            posts.append(post)
            self.db.execute(
                """INSERT INTO submissions(mode,post,stage,arm,generation,at,created,retry_at,note_id,draft_digest)
                   VALUES('public',?,?,?,5,?,?,?,?,?)""",
                (post.post.post_id, stage, arm, born + 700, born, retry_at, nid, "prior-text"),
            )
        self.args.workers = 2
        accepted, abstained = [p.post.post_id for p in posts[:2]]
        def assess(post, *args, **kwargs):
            note = ProposedMisleadingNote(post_id=post.post.post_id, note_text="New context. https://example.org/report",
                                          misleading_tags=["outdated_information"])
            return compete.Draft("positive", note, 0.2, generated=True)
        with (patch("public_quota.time.time", return_value=self.now),
              patch("public_quota.refresh", return_value=2),
              patch("public_quota.classify", side_effect=lambda batch, model: [3] * len(batch)),
              patch("public_quota.verify_positive", side_effect=lambda p, *a, **kw: "review" if p.post.post_id == accepted else None),
              patch("compete.flush") as send):
            self.assertEqual(public_quota.step(self.db,self.args,posts,assess,compete.remember,send,compete.END,2),2)
            self.assertEqual(public_quota.step(self.db,self.args,posts,assess,compete.remember,send,compete.END,2),0)
            send.assert_called_once()
        saved = self.db.execute("SELECT stage,arm,draft_digest,body FROM submissions WHERE post=?", (accepted,)).fetchone()
        self.assertEqual(tuple(saved[:2]), ("ready", public_quota.ARM))
        self.assertNotEqual(saved[2], "prior-text")
        self.assertIn("New context.", saved[3])
        self.assertEqual(tuple(self.db.execute("SELECT stage,arm,draft_digest FROM submissions WHERE post=?",
                                              (abstained,)).fetchone()), ("expired", "incumbent", "prior-text"))
        audit = self.db.execute("SELECT prior_arm,prior_generation,prior_digest,attempts FROM public_expired_draft_research WHERE post=?",
                                (accepted,)).fetchone()
        self.assertEqual(tuple(audit), ("challenger", 5, "prior-text", 1))
        self.assertEqual(self.db.execute("SELECT count(*) FROM submissions").fetchone()[0], len(rows))
        group, = public_quota.feedback(self.db, compete.START, compete.END, self.now)["expired_draft_research"]
        self.assertEqual((group["selected_posts"], group["researched_posts"], group["drafted_posts"], group["confirmed_notes"]),
                         (2, 2, 2, 0))
        nid = str((int(self.now * 1000) - 1288834974657) << 22)
        self.db.execute("UPDATE submissions SET stage='confirmed',note_id=? WHERE post=?", (nid, accepted))
        self.db.executemany("INSERT INTO public_rating_receipts VALUES(?,?,?,?,?,?)",
                            [(nid, accepted, saved[2], 72, "CRH", 73 * 3600),
                             (nid, accepted, "prior-text", 168, "CRNH", 169 * 3600)])
        score, = public_quota.feedback(self.db, compete.START, compete.END, self.now + 181 * 3600)["expired_draft_research"]
        self.assertEqual((score["confirmed_notes"], score["at_72h_CRH"], score["at_168h_missing"]), (1, 1, 1))

    def test_quota_research_recovers_service_errors_after_backoff(self):
        ids = ["fresh", "recovered", "waiting", "unneeded", "unverified", "expired"]
        posts = [self.arrive(pid) for pid in ids]
        posts[-1].post.created_at = datetime.fromtimestamp(self.now - public_quota.HORIZON, UTC)
        for pid, outcome, age in [
            ("fresh", None, 0), ("recovered", "error", 1200), ("waiting", "error", 1199),
            ("unneeded", "NO NOTE NEEDED", 4000), ("unverified", "unverified", 4000),
            ("expired", "error", 4000),
        ]:
            self.db.execute(
                "INSERT INTO public_quota_candidates(post,level,outcome,attempts,last_attempt) VALUES(?,3,?,?,?)",
                (pid, outcome, 3 if outcome else 0, self.now - age),
            )
        self.assertEqual(
            [p.post.post_id for p in public_quota.candidates(self.db, posts, "test", self.now, self.args.log)],
            ["fresh", "recovered"],
        )

    def test_refused_queue_uses_fresh_checkable_lead_after_stronger_choices(self):
        posts = [self.arrive(pid) for pid in ("source","empty","skip","record")]
        posts[0].note_request_suggestions = [{"suggestion":"Check the dated register"}]
        posts[2].suggested_source_links_with_counts = [{"url":"https://example.org"}]
        self.db.executemany("INSERT INTO public_quota_candidates(post,level) VALUES(?,?)",
                            [("source",1),("empty",1),("skip",0),("record",2)])
        def selected(**kwargs):
            return [p.post.post_id for p in public_quota.candidates(self.db,posts,"test",self.now,self.args.log,**kwargs)]
        self.assertEqual(selected(), ["record"])
        self.db.execute("UPDATE public_quota_candidates SET attempts=1,outcome='unverified' WHERE post='record'")
        self.assertEqual(selected(), [])
        self.db.execute("""INSERT INTO submissions(mode,post,arm,stage,created,retry_at)
                           VALUES('public','blocked',?,'ready',?,?)""", (public_quota.ARM,self.now-60,self.now+1800))
        self.assertEqual(selected(), ["source"])
        self.db.execute("UPDATE public_quota_candidates SET attempts=1,outcome='NO NOTE NEEDED' WHERE post='source'")
        self.assertEqual(selected(), [])
        self.assertEqual(selected(open_quota_fallback=True), ["empty"])

    @patch("public_source_review.review_for_public_send", new=Mock(return_value="approved"))
    def test_prepare_one_verified_draft_before_a_matched_quota_release(self):
        self.args.workers = 2
        compete.save(self.db,"quota_driven_public",True)
        created = self.now - 86400 + 100
        note_id = str((int(created*1000) - 1288834974657) << 22)
        self.db.execute("""INSERT INTO submissions(mode,post,stage,at,note_id)
                           VALUES('public','old','confirmed',?,?)""",(created,note_id))
        closed = {"can_write_notes":False,"remaining_quota":0,"daily_writing_limit":1,"notes_written_in_past_24_hours":1}
        self.assertIsNone(public_quota.next_rolling_slot(self.db,dict(closed,notes_written_in_past_24_hours=2),self.now))
        self.assertEqual(public_quota.next_rolling_slot(self.db,closed,self.now), self.now+100)
        posts = [self.arrive(pid) for pid in ("fresh","aging")]
        posts[1].post.created_at = datetime.fromtimestamp(created-1,UTC)
        for post in posts:
            self.db.execute("INSERT INTO public_quota_candidates(post,level) VALUES(?,2)",(post.post.post_id,))
        note = ProposedMisleadingNote(post_id="fresh",note_text="The public register gives the date. https://example.org",
                                      misleading_tags=["factual_error"])
        with (patch.object(public_quota.time,"time",return_value=self.now),
              patch.object(public_quota,"quota",return_value=closed),
              patch.object(public_quota,"study",return_value=(compete.Draft("positive",note,.2,generated=True),"gateway_pages")) as study,
              patch.object(compete,"submit_note") as submit):
            for expected in (1,0):
                self.assertEqual(public_quota.step(self.db,self.args,posts,None,compete.remember,compete.flush,compete.END,2),expected)
            study.assert_called_once()
            self.assertEqual(study.call_args.args[0].post.post_id, "fresh")
            submit.assert_not_called()
        snap = compete.setting(self.db,"public_quota_snapshot")
        self.assertEqual(snap["next_check"],self.now+101)
        with (patch.object(compete.time,"time",return_value=self.now+101),
              patch.object(public_quota,"quota",return_value=dict(closed,remaining_quota=1,can_write_notes=True)),
              patch.object(compete,"submit_note",return_value={"data":{"id":"99"}}) as submit):
            compete.flush(self.db,self.args.log,"public")
            self.assertEqual(submit.call_args.args[0].post_id,"fresh")

    def test_release_research_waits_for_quota_then_compares_the_new_feed(self):
        self.args.public_research_on_quota = self.args.public_quota_fill = True
        self.args.public_corpus = False
        self.args.workers = self.args.posts = 2
        compete.save(self.db, "quota_driven_public", True)
        compete.save(self.db, "public_research_on_quota", True)
        compete.save(self.db, "sync_after_public", self.now + 3600)
        old, fresh = self.arrive("old"), self.arrive("fresh")
        def note(pid):
            return ProposedMisleadingNote(post_id=pid, note_text="The register gives this date. https://example.org",
                                         misleading_tags=["factual_error"])
        self.db.execute("""INSERT INTO submissions(mode,post,arm,stage,created,at,body,screened_digest,draft_digest)
                           VALUES('public','old','incumbent','ready',?,?,?,'old','old')""",
                        (self.now, self.now, note("old").model_dump_json()))
        closed = {"can_write_notes": False, "daily_writing_limit": 10, "notes_written_in_past_24_hours": 10,
                  "remaining_quota": 0}
        with (patch("compete.time.time", return_value=self.now) as clock,
              patch("compete.fetch", side_effect=[("public",[old],None),("public",[old,fresh],None)]),
              patch("public_quota.quota", return_value=closed) as quota,
              patch("public_quota.classify", return_value=[3]) as rank,
              patch("public_quota.study", return_value=(compete.Draft("positive",note("fresh"),.3),"gateway_pages")) as study,
              patch("public_source_review.review_for_public_send", return_value="approved") as review,
              patch("compete.submit_note", return_value={"data":{"id":"991"}}) as submit):
            compete.batch(self.db, self.args)
            rank.assert_not_called()
            study.assert_not_called()
            review.assert_not_called()
            submit.assert_not_called()
            clock.return_value += 181
            opened = dict(closed, can_write_notes=True, remaining_quota=1, notes_written_in_past_24_hours=9)
            quota.side_effect = [opened, opened, closed]
            compete.batch(self.db, self.args)
            self.assertEqual([p.post.post_id for p in rank.call_args.args[0]], ["fresh"])
            self.assertEqual(study.call_args.args[0].post.post_id, "fresh")
            self.assertEqual(review.call_args.args[0].post_id, "fresh")
            self.assertEqual(submit.call_args.args[0].post_id, "fresh")
            self.assertEqual(self.db.execute("SELECT stage FROM submissions WHERE post='old'").fetchone()[0], "ready")

    def test_quota_second_page_uses_official_cursor_only_with_capacity(self):
        self.args.posts = self.args.public_page_size = self.args.workers = 2
        head, extra, expired = [self.arrive(pid) for pid in ("head", "extra", "expired")]
        expired.post.created_at = datetime.fromtimestamp(self.now - public_quota.HORIZON, UTC)
        visited = []
        def assess(post, *args, **kwargs):
            visited.append(post.post.post_id)
            return compete.Draft("NO NOTE NEEDED")
        with (patch("public_quota.time.time", return_value=self.now),
              patch("public_quota.refresh", side_effect=[0, 1, 1]),
              patch("public_quota.classify", return_value=[2, 3]),
              patch("public_quota.get_public_page", return_value=([head, extra, expired], "further")) as feed):
            for expected in (0, 1, 1):
                used = public_quota.step(self.db, self.args, [head], assess, compete.remember,
                                         compete.flush, compete.END, 2, next_page="page2")
                self.assertEqual(used, expected)
            feed.assert_called_once_with(2, "page2")
        self.assertEqual(visited, ["extra", "head"])

    def test_freeze_before_research_with_error_and_restart(self):
        post = self.arrive("p")
        post.post.text = "edited text with later information"
        compete.capture_public_head(
            self.db, [post], self.now + 1, priority_model="test"
        )
        with patch.object(priority, "triage", side_effect=ValueError):
            priority.assess_pending(self.db, "test", self.now, self.args.log)
        with patch.object(priority, "triage", return_value=[2]) as judge:
            priority.assess_pending(self.db, "test", self.now + 30, self.args.log)
            judge.assert_not_called()
            priority.assess_pending(self.db, "test", self.now + 301, self.args.log)
            self.assertEqual(judge.call_args.args[0][0]["text"], "original p")
        self.assertEqual(
            tuple(
                self.db.execute(
                    "SELECT level,frozen_input FROM public_post_priority"
                ).fetchone()
            ),
            (2, None),
        )

    def test_batch_order_keeps_capacity_and_falls_back_on_missing(self):
        posts = {
            p: self.arrive(p, level) for p, level in (("A", 0), ("B", 3), ("C", 2))
        }
        with patch.object(priority, "sha256") as digest:
            digest.return_value.digest.return_value = bytes([255])
            self.assertEqual(
                list(
                    priority.batch_order(
                        self.db, posts, 2, 1, "test", self.now, self.args.log
                    )
                ),
                ["B", "C"],
            )
            self.db.execute(
                "UPDATE public_post_priority SET level=NULL,retry_at=? WHERE post='C'",
                (self.now + 500,),
            )
            self.assertEqual(
                list(
                    priority.batch_order(
                        self.db, posts, 2, 1, "test", self.now, self.args.log
                    )
                ),
                ["A", "B"],
            )

    def test_fresh_reach_tie_break_only_reorders_equally_checkable_posts(self):
        items = {
            pid: self.arrive(pid, level)
            for pid, level in (("a", 1), ("b", 1), ("c", 3), ("d", 1))
        }
        for pid, metric in (("b", 100000), ("d", 200000)):
            items[pid].post.impression_count = metric
        items["d"].post.created_at = datetime.fromtimestamp(self.now - reach.FRESH, UTC)
        with patch.object(priority, "sha256") as digest:
            digest.return_value.digest.return_value = bytes([255])
            self.assertEqual(
                list(
                    priority.batch_order(
                        self.db,
                        items,
                        3,
                        2,
                        "test",
                        self.now,
                        self.args.log,
                        fresh_reach=True,
                    )
                ),
                ["c", "b", "a"],
            )
            digest.return_value.digest.return_value = bytes([0])
            self.assertEqual(
                list(
                    priority.batch_order(
                        self.db,
                        items,
                        3,
                        2,
                        "test",
                        self.now,
                        self.args.log,
                        fresh_reach=True,
                    )
                ),
                ["a", "b", "c"],
            )

    def test_publication_counts_only_reach_observed_before_the_note(self):
        created = self.now - 20
        for pid, seconds, initial, crossing in (
            ("early", 60, 100000, None),
            ("crossed", 90, 100, 80),
            ("later", 120, 100, 130),
            ("boundary", 4 * 3600, 100000, None),
            ("missing", None, 100, None),
        ):
            self.arrive(pid)
            self.db.execute(
                "UPDATE public_feed_impressions SET impressions=? WHERE post=?",
                (initial, pid),
            )
            if crossing is not None:
                self.db.execute(
                    "INSERT INTO public_early_reach VALUES(?,?,100000)",
                    (pid, created + crossing),
                )
            nid = (
                str((int((created + seconds) * 1000) - 1288834974657) << 22)
                if seconds is not None
                else None
            )
            self.db.execute(
                "INSERT INTO submissions(mode,post,stage,at,note_id) VALUES('public',?,'confirmed',?,?)",
                (pid, self.now, nid),
            )
        groups = reach.metrics(self.db, compete.START, compete.END, self.now + 14400)[
            "by_first_observation"
        ]["before_scoring"]
        low = groups["under_4h/under_100k"]
        high = groups["under_4h/100k_plus"]
        self.assertEqual(
            (
                low["confirmed"],
                low["confirmed_before_4h"],
                low["confirmed_before_4h_with_observed_100k"],
            ),
            (3, 2, 1),
        )
        self.assertEqual(low["confirmed_missing_publication_age"], 1)
        hot = reach.intake_metrics(self.db, compete.START, compete.END, self.now + 14400)[
            "observed_high_before_4h"
        ]["before_scoring"]
        self.assertEqual((hot["already_high"]["arrivals"], hot["grew_to_high"]["arrivals"]), (2, 2))
        self.assertEqual(hot["grew_to_high"]["confirmed_before_4h_with_observed_100k"], 1)
        self.assertAlmostEqual(hot["grew_to_high"]["median_minutes_until_4h"], (14400 - 105) / 60)
        at_arrival = reach.intake_metrics(self.db, compete.START, compete.END, self.now)
        self.assertNotIn("grew_to_high", at_arrival["observed_high_before_4h"]["before_scoring"])
        forecast = reach.metrics(self.db, compete.START, compete.END, self.now + 14400)[
            "by_first_observation_signal"
        ]["before_scoring"]["neither"]
        self.assertEqual((forecast["arrivals"], forecast["confirmed"], forecast["rated_72h"]), (3, 3, 0))
        self.assertEqual(
            (
                high["confirmed"],
                high["confirmed_before_4h"],
                high["confirmed_before_4h_with_observed_100k"],
            ),
            (2, 1, 1),
        )

    def test_legacy_reach_receipts_remain_readable_before_and_after_migration(self):
        self.arrive("archived")
        self.db.execute("ALTER TABLE public_reach_trials DROP COLUMN entry")
        self.db.execute(
            """INSERT INTO public_reach_trials(post,model,generation,policy,at,arm)
               VALUES('archived','test',1,'old',?,'usual')""",
            (self.now,),
        )
        before = reach.metrics(self.db, compete.START, compete.END, self.now)["trial"]
        self.assertEqual(before[0]["by_entry"]["ordinary"]["assigned"], 1)
        reach.initialize(self.db)
        self.assertEqual(
            before,
            reach.metrics(self.db, compete.START, compete.END, self.now)["trial"],
        )

    def test_recover_hot_unchosen_post_after_pair_closes(self):
        self.args.public_fresh_reach = True
        self.args.public_corpus = False
        posts = {
            pid: self.arrive(pid, 2)
            for pid in ("picked", "other", "quality", "pending")
        }
        for pid, context in posts.items():
            context.post.impression_count = reach.HIGH
            priority.remember_first_outcome(self.db, "test", pid, "nonpositive")
            self.db.execute("INSERT INTO public_attempts VALUES(0,?,1)", (pid,))
            self.db.execute(
                "INSERT INTO quality_assignments(generation,mode,post,arm,outcome) VALUES(1,'public',?,'incumbent',?)",
                (pid, None if pid == "pending" else "skipped"),
            )
        reach.observe(self.db, list(posts.values()), self.now)
        tid = self.db.execute(
            """INSERT INTO public_priority_trials(model,rule,arm,fifo,ranked,pick,at,generation,policy)
               VALUES('test','rule','fifo','picked','other','picked',?,1,'old')""",
            (self.now,),
        ).lastrowid
        self.db.execute(
            "UPDATE public_post_priority SET trial_id=? WHERE post IN ('other','picked')",
            (tid,),
        )
        self.assertEqual(
            dict(reach.candidates(self.db, "test", self.now)),
            {"quality": "skipped_quality"},
        )
        self.db.execute(
            "UPDATE public_priority_trials SET outcome='nonpositive' WHERE id=?", (tid,)
        )
        self.assertEqual(
            dict(reach.candidates(self.db, "test", self.now)),
            {"quality": "skipped_quality", "other": "unchosen_in_completed_pair"},
        )
        self.assertFalse(
            list(reach.candidates(self.db, "test", self.now + reach.FRESH))
        )
        with (
            patch("compete.time.time", return_value=self.now + 2),
            patch(
                "compete.get_public_page", return_value=([posts["other"]], None)
            ) as lookup,
        ):
            self.assertEqual(
                compete.recover_deferred_public_posts(
                    self.db, self.args, [], "next", 100
                ),
                [posts["other"]],
            )
            lookup.assert_called_once_with(100, "next")
        context = posts["other"]
        context.post.impression_count = reach.HIGH - 1
        self.assertIsNone(
            reach.extra_trial(
                self.db,
                "test",
                {"other": context},
                self.now + 2,
                compete.START,
                1,
                "new",
            )
        )
        context.post.impression_count = reach.HIGH
        pid, arm, _, _ = reach.extra_trial(
            self.db, "test", {"other": context}, self.now + 2, compete.START, 1, "new"
        )
        self.assertEqual(pid, "other")
        row = reach.metrics(self.db, compete.START, compete.END, self.now + 3)["trial"][
            0
        ]
        self.assertEqual(row["by_entry"]["unchosen_in_completed_pair"]["assigned"], 1)
        self.assertEqual(row["arm"], arm)
        self.assertEqual(
            self.db.execute(
                "SELECT pick,outcome FROM public_priority_trials WHERE id=?", (tid,)
            ).fetchone()[:],
            ("picked", "nonpositive"),
        )
        self.assertEqual(
            quality.summary(self.db, 1, "public")["incumbent"]["reserved"], 0
        )

    def test_restore_early_gap_only_from_matching_first_ordinary_skip(self):
        self.arrive("known", 2)
        self.arrive("conflicting", 2)
        self.arrive("published", 2)
        before = self.now - 10
        events = []
        for pid, initial, final in (("known", "NOT ENOUGH EVIDENCE", "skipped"),
                                    ("conflicting", "NO NOTE NEEDED", "skipped"),
                                    ("published", "NOT ENOUGH EVIDENCE", "positive"),
                                    ("conflicting", "NOT ENOUGH EVIDENCE", "skipped")):
            stamp = datetime.fromtimestamp(before, UTC).isoformat()
            events.append({"event": "decision", "mode": "public", "generation": 1, "post_id": pid,
                           "incumbent": initial, "outcome": final, "at": stamp})
            before += 1
        self.args.log.write_text("".join(json.dumps(e) + "\n" for e in events))
        self.db.execute("UPDATE public_post_priority SET first_outcome='NOT ENOUGH EVIDENCE'")
        priority.restore_first_outcomes(self.db, "test", self.now, self.args.log)
        times = dict(self.db.execute("SELECT post,first_gap_at FROM public_post_priority"))
        self.assertEqual(times, {"known": self.now - 10, "conflicting": None, "published": None})

    def test_timed_gap_needs_a_later_feed_reading_and_growing_reach(self):
        created = self.now - 2 * 3600
        posts = {}
        for pid in ("A", "B", "other_trial", "flat", "missing", "slow", "late", "closed", "too_recent"):
            post = self.arrive(pid, 2)
            posts[pid] = post
            post.post.created_at = datetime.fromtimestamp(created, UTC)
            post.post.impression_count = {"flat": 45_000, "missing": None, "slow": 49_999}.get(pid, 65_000)
            self.db.execute("UPDATE public_feed_impressions SET seen_at=?,created=?,impressions=45000 WHERE post=?",
                            (created + 2000, created, pid))
            if pid != "other_trial":
                self.db.execute("DELETE FROM public_evidence_retry WHERE post=?", (pid,))
            outcome = "NO NOTE NEEDED" if pid == "closed" else "NOT ENOUGH EVIDENCE"
            decision = {"late": self.now, "too_recent": self.now - 590}.get(pid, created + 3700)
            priority.remember_first_outcome(self.db, "test", pid, outcome, decision)
        def observe(requested, at):
            reach.observe(self.db, list(posts.values()), at, requested=requested)

        observe(self.now - 1, self.now + 1)
        self.assertEqual(self.db.execute("SELECT count(*) FROM public_gap_followup").fetchone()[0], 0)
        observe(self.now, self.now + 1)
        counts = reach.metrics(self.db, compete.START, compete.END, self.now + 1)["timed_evidence_gaps"]["coverage"][0]
        self.assertEqual((counts["early_gaps"], counts["revisited_2_to_4h"], counts["observed_growth_below_100k"]),
                         (7, 6, 3))
        self.assertEqual(dict(reach.candidates(self.db, "test", self.now + 2)),
                         {"A": reach.TIMED_GAP, "B": reach.TIMED_GAP})
        # A later decreasing counter cannot trigger a first assignment even while its average pace is high.
        posts["A"].post.impression_count = 64_999
        def assign(pid, policy="initial", at=None):
            return reach.extra_trial(self.db, "test", {pid: posts[pid]}, self.now + 5 if at is None else at,
                                     compete.START, 1, policy)
        self.assertIsNone(assign("A"))
        posts["A"].post.impression_count = 65_000
        allocated = {}
        for pid in ("A", "B"):
            row = assign(pid)
            allocated[row[1]] = pid
            self.assertEqual(row[0], pid)
        self.assertEqual(set(allocated), {"search", "usual"})
        self.assertEqual(self.db.execute("SELECT count(*) FROM submissions").fetchone()[0], 0)
        # Initialization and a weaker reading keep an existing reservation and its frozen search policy.
        compete.initialize(self.db)
        search = allocated["search"]
        posts[search].post.impression_count = None
        self.assertEqual(assign(search, "replacement"), (search, "search", 1, "initial"))
        self.assertIsNone(assign(search, at=created + reach.FRESH))
        self.assertIsNone(assign(allocated["usual"]))
        with self.db:
            reach.finish(self.db, search, compete.Draft("NOT ENOUGH EVIDENCE"))
        self.assertIsNone(assign(search))
        # The same below-100k signal can appear on a later poll for a post that had initially been flat.
        posts["flat"].post.impression_count = 55_000
        observe(self.now + 30, self.now + 31)
        self.assertEqual(tuple(self.db.execute("SELECT observed,growth_at FROM public_gap_followup WHERE post='flat'").fetchone()),
                         (self.now + 1, self.now + 31))
        # An ordinary post can produce several drafts after assignment and counts only once.
        for _ in range(2):
            with patch("compete.time.time", return_value=self.now + 30):
                ordinary = compete.Draft("nonpositive", generated=True)
                compete.remember(self.db, "public", posts[allocated["usual"]], rsi.Trial(1, "test", "", "", "screen"),
                                 (ordinary, None, None, compete.Draft("skipped")), "public/test")
        # Mature missing receipts, non-submissions and same-text results have distinct denominators.
        self.db.execute("""INSERT INTO submissions(mode,post,stage,at,note_id,draft_digest)
                           VALUES('public',?,'confirmed',?,'n','submitted')""", (allocated["usual"], self.now + 60))
        self.db.execute("INSERT INTO public_rating_receipts VALUES('n',?,'different',72,'CRH',?)",
                        (allocated["usual"], 73 * 3600))
        self.db.execute("INSERT INTO public_rating_receipts VALUES('n',?,'submitted',168,'CRH',?)",
                        (allocated["usual"], 169 * 3600))
        self.db.execute("INSERT INTO public_status_changes(note_id,rating,observed_at) VALUES('n','CRH',?)",
                        (self.now + 168 * 3600,))
        report = reach.metrics(self.db, compete.START, compete.END, self.now + 190 * 3600)["timed_evidence_gaps"]
        arms = {r["arm"]: r for r in report["arms"]}
        self.assertEqual((arms["usual"]["drafted_after_assignment"], arms["usual"]["drafted_after_assignment_usual_routes"],
                          arms["usual"]["mature_drafted_72h"], arms["search"]["drafted_after_assignment"]), (1, 1, 1, 0))
        self.assertEqual((arms["search"]["no_submission_72h"], arms["usual"]["missing_72h"],
                          arms["usual"]["CRH_168h"], arms["usual"]["latest_CRH"]), (1, 1, 1, 1))

    def test_later_reach_crossing_allocation_and_receipts(self):
        posts = [self.arrive(str(i), 2) for i in range(4)]
        self.args.public_fresh_reach = True
        for i, p in enumerate(posts):
            pid = p.post.post_id
            self.db.execute(
                "UPDATE public_feed_impressions SET impressions=90000 WHERE post=?",
                (pid,),
            )
            self.db.execute("DELETE FROM public_evidence_retry WHERE post=?", (pid,))
            priority.remember_first_outcome(
                self.db,
                "test",
                pid,
                "NO NOTE NEEDED" if i == 2 else "NOT ENOUGH EVIDENCE",
            )
            p.post.impression_count = 99000
        reach.observe(self.db, posts, self.now)
        for p in posts:
            p.post.impression_count = 100000
        reach.observe(self.db, posts, self.now + 2)
        reach.observe(self.db, posts, self.now + 20)
        self.assertEqual(
            self.db.execute(
                "SELECT DISTINCT observed FROM public_early_reach"
            ).fetchall()[0][0],
            self.now + 2,
        )
        self.assertIsNone(
            reach.extra_trial(
                self.db, "test", {"2": posts[2]}, self.now + 5, compete.START, 1, "same"
            )
        )
        self.assertIsNone(
            reach.extra_trial(
                self.db,
                "test",
                {"3": posts[3]},
                self.now + reach.FRESH,
                compete.START,
                1,
                "same",
            )
        )

        def positive(post, *args, **kwargs):
            note = ProposedMisleadingNote(
                post_id=post.post.post_id,
                note_text="Source. https://example.org",
                misleading_tags=[],
            )
            return compete.Draft("positive", note=note, score=0.75, generated=True)

        outcomes = []
        with (
            patch("compete.time.time", return_value=self.now + 5),
            patch("compete.flush") as flush,
        ):
            for post in posts[:2]:
                outcomes.append(
                    compete.run_priority_search(self.db, self.args, [post], positive)
                )
                self.assertEqual(
                    compete.run_priority_search(self.db, self.args, [post], positive), 0
                )
            flush.assert_called_once()
        self.assertEqual(sorted(outcomes), [0, 1])
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM submissions").fetchone()[0], 1
        )
        (pid,) = self.db.execute(
            "SELECT post FROM public_reach_trials WHERE arm='search'"
        ).fetchone()
        self.db.execute(
            "UPDATE submissions SET stage='confirmed',note_id='n',receipt_digest=draft_digest WHERE post=?",
            (pid,),
        )
        self.db.execute(
            """INSERT INTO public_rating_receipts SELECT 'n',post,draft_digest,72,'NMR',73*3600
                          FROM submissions WHERE post=?""",
            (pid,),
        )
        self.db.execute(
            "INSERT INTO public_rating_receipts VALUES('n',?,'different',168,'CRH',169*3600)",
            (pid,),
        )
        # A later ordinary submission in the control arm counts in the assigned-post denominator.
        self.db.execute(
            """INSERT INTO submissions(mode,post,stage,at,note_id,draft_digest,arm)
                 SELECT 'public',post,'confirmed',?,'m','match','incumbent' FROM public_reach_trials WHERE arm='usual'""",
            (self.now + 250,),
        )
        self.db.execute("""INSERT INTO public_rating_receipts SELECT 'm',post,'match',168,'CRH',169*3600
                           FROM public_reach_trials WHERE arm='usual'""")
        report = reach.metrics(
            self.db, compete.START, compete.END, self.now + 190 * 3600
        )
        self.assertEqual(
            report["by_first_observation"]["before_scoring"]["under_4h/under_100k"][
                "observed_later_at_100k_before_4h"
            ],
            4,
        )
        arms = {r["arm"]: r for r in report["trial"]}
        self.assertEqual(
            (
                arms["search"]["NMR_72h"],
                arms["search"]["missing_168h"],
                arms["usual"]["CRH_168h"],
            ),
            (1, 1, 1),
        )
        self.assertEqual(
            (arms["usual"]["confirmed"], arms["usual"]["confirmed_from_extra"]), (1, 0)
        )

    def test_extra_search_keeps_the_verified_negative_for_feedback_without_submitting(
        self,
    ):
        posts = [self.arrive(str(i), 2) for i in range(2)]
        self.args.learn_from_feedback = True

        def negative(post, *args, **kwargs):
            note = ProposedMisleadingNote(
                post_id=post.post.post_id,
                note_text="Context. https://example.org/a",
                misleading_tags=[],
            )
            return compete.Draft("nonpositive", note, -0.36, generated=True)

        with (
            patch("compete.time.time", return_value=self.now),
            patch("compete.flush") as flush,
        ):
            self.assertEqual(
                compete.run_priority_search(self.db, self.args, posts, negative), 1
            )
            flush.assert_not_called()
        example = self.db.execute(
            """SELECT t.pick,t.generation,l.post,l.generation,l.draft,l.score,l.positive,l.selected
               FROM public_priority_trials t JOIN learning_examples l ON l.post=t.pick
               WHERE l.model=t.model AND l.mode='public'"""
        ).fetchone()
        self.assertIsNotNone(example)
        self.assertEqual(tuple(example[:2]), tuple(example[2:4]))
        self.assertEqual(
            tuple(example[4:]), ("Context. https://example.org/a", -0.36, 0, 0)
        )
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM submissions").fetchone()[0], 0
        )

    def test_reserved_slot_survives_restart_and_confirmed_text_only(self):
        posts = [self.arrive(str(i), level) for i, level in enumerate([0, 3, 1, 2])]
        visible = {p.post.post_id for p in posts}
        choice = priority.next_trial(
            self.db, "test", visible, self.now, compete.START, 1, "same policy"
        )
        self.assertEqual(
            choice,
            priority.next_trial(
                self.db,
                "test",
                visible,
                self.now,
                compete.START,
                10,
                "different policy",
            ),
        )
        pid, arm = choice[1:3]

        def assess(post, log, policy, **kwargs):
            self.assertEqual((post.post.post_id, policy), (pid, "same policy"))
            note = ProposedMisleadingNote(
                post_id=pid,
                note_text="Correction. https://example.org/doc",
                misleading_tags=[],
            )
            return compete.Draft("positive", note=note, score=1.0, generated=True)

        with (
            patch("compete.time.time", return_value=self.now),
            patch("compete.flush") as flush,
        ):
            self.assertEqual(
                compete.run_priority_search(self.db, self.args, posts, assess), 1
            )
            flush.assert_called_once()
        second = priority.next_trial(
            self.db, "test", visible, self.now, compete.START, 1, "same policy"
        )
        self.assertNotEqual(arm, second[2])
        self.assertNotIn(second[1], {"0", "1"})
        self.db.execute(
            "UPDATE submissions SET stage='confirmed',note_id='100',receipt_digest='wrong' WHERE post=?",
            (pid,),
        )
        self.db.execute(
            "INSERT INTO official_quality VALUES('public',?,1,'CRH',?)",
            (pid, 72 * 3600),
        )
        endpoint = self.now + 93 * 3600

        def result():
            return priority.metrics(self.db, compete.START, compete.END, endpoint)[0][
                "extra_search"
            ][arm]

        self.assertEqual(result()["mature_unknown"], 1)
        for metric in (
            "crh_per_mature_slot_bounds",
            "crh_per_mature_drafted_post_bounds",
            "crh_per_mature_confirmed_note_bounds",
        ):
            self.assertEqual(result()[metric], [0, 1])
        self.db.execute(
            "UPDATE submissions SET receipt_digest=draft_digest WHERE post=?", (pid,)
        )
        self.assertEqual(result()["mature_crh"], 1)
        self.assertEqual(result()["crh_per_mature_confirmed_note_bounds"], [1, 1])
        self.assertEqual(
            0,
            priority.metrics(self.db, compete.START, compete.END, self.now)[0][
                "extra_search"
            ][arm]["mature_assigned"],
        )

        digest = self.db.execute(
            "SELECT draft_digest FROM submissions WHERE post=?", (pid,)
        ).fetchone()[0]
        self.db.execute(
            "UPDATE public_feed_impressions SET created=? WHERE post=?",
            (self.now - 7 * 3600, pid),
        )

        def observe(nid, text_digest, rating, hours):
            quality.observe_receipt(
                self.db,
                {"id": nid, "status": rating},
                "public",
                pid,
                hours * 3600,
                digest=text_digest,
            )

        def week(hours):
            cohorts = priority.metrics(
                self.db, compete.START, compete.END, self.now + hours * 3600
            )
            return cohorts[0]["extra_search"][arm]["at_seven_days"]

        observe("other", digest, "CRH", 168)
        observe("100", "other digest", "CRH", 168)
        observe("100", digest, "CRH", 180)
        self.assertEqual(week(189)["unknown"], 1)
        self.assertEqual(week(189)["crh_rate_bounds"]["confirmed_note"], [0, 1])
        observe("100", digest, "CRH", 72)
        observe("100", digest, "NMR", 168)
        observe("100", digest, "CRH", 169)
        self.assertEqual(week(183)["awaiting_maturity"], 1)
        self.assertEqual(week(183)["exact_receipts"], 1)
        self.assertEqual(week(189)["nmr"], 1)
        self.assertEqual(week(189)["from_72h"], {"CRH_to_NMR": 1})
        self.assertEqual(week(189)["crh_rate_bounds"]["slot"], [0, 0])

    def test_shadow_missing_rating_and_no_double_count_across_phases(self):
        self.arrive("A", 0)
        self.arrive("B", 3)
        self.db.execute(
            "INSERT INTO submissions(mode,post,stage,at,note_id) VALUES('public','B','confirmed',?,'123')",
            (self.now,),
        )
        for window in (0, compete.START):
            self.db.execute("INSERT INTO public_attempts VALUES(?,'B',1)", (window,))

        def stats(now):
            return priority.metrics(self.db, compete.START, compete.END, now)[0][
                "shadow_half_budget"
            ]

        self.assertEqual(stats(self.now)["mature_complete_pairs"], 0)
        self.assertEqual(stats(self.now + 93 * 3600)["missing_mature_pairs"], 1)
        self.db.execute(
            "INSERT INTO official_quality VALUES('public','B',1,'CRH',?)", (72 * 3600,)
        )
        s = stats(self.now + 93 * 3600)
        self.assertEqual(
            (
                s["mature_complete_pairs"],
                s["ranked_only_crh"],
                s["ranked_drafted"],
                s["fifo_crh"],
            ),
            (1, 1, 1, 0),
        )

    def test_levels_separate_attempt_yield_from_age_matched_note_quality(self):
        for i in range(7):
            self.arrive(str(i), 2 if i < 6 else None)
            self.db.execute(
                "INSERT INTO public_attempts VALUES(0,?,?)", (str(i), i < 5)
            )
        # Multiple attempts on a post and multiple windows still count once.
        self.db.execute("INSERT INTO public_attempts VALUES(?,'1',1)", (compete.START,))
        old = self.now + 95 * 3600
        for pid, stage, at, official in (
            ("0", "confirmed", self.now, "CRH"),
            ("1", "confirmed", self.now, "NMR"),
            ("2", "confirmed", self.now, None),
            ("3", "sending", self.now, None),
            ("4", "confirmed", old - 5 * 3600, None),
        ):
            if pid == "4":
                self.db.execute(
                    "UPDATE public_feed_impressions SET created=?,seen_at=? WHERE post=?",
                    (old - 7 * 3600, old - 6 * 3600, pid),
                )
            self.db.execute(
                "INSERT INTO submissions(mode,post,stage,at,note_id) VALUES('public',?,?,?,?)",
                (pid, stage, at, pid if stage == "confirmed" else None),
            )
            if official:
                self.db.execute(
                    "INSERT INTO official_quality VALUES('public',?,?,?,?)",
                    (pid, int(official == "CRH"), official, 72 * 3600),
                )
        data = priority.metrics(self.db, compete.START, compete.END, old)[0][
            "by_priority_level"
        ]
        group = data["specific_record"]
        self.assertEqual(
            [
                group[k]
                for k in (
                    "arrivals",
                    "attempted",
                    "drafted",
                    "confirmed",
                    "observed_72h",
                    "awaiting_72h",
                    "missed_observation",
                )
            ],
            [6, 6, 5, 4, 2, 1, 1],
        )
        self.assertEqual(group["crh_fraction_of_observed_notes"], 0.5)
        self.assertEqual(group["crh_per_mature_attempt_bounds"], [1 / 5, 3 / 5])
        self.assertEqual(group["crh_per_mature_drafted_post_bounds"], [1 / 4, 3 / 4])
        self.assertIsNone(data["unscored"]["crh_fraction_of_observed_notes"])

    def test_new_tie_arms_balance_separately_and_resume_before_reranking(self):
        posts = [
            self.arrive(str(i), level) for i, level in enumerate([2, 2, 2, 2, 1, 3])
        ]
        visible = {p.post.post_id: p for p in posts}
        with patch(
            "compete.public_priority_ties.live_choice",
            side_effect=lambda pair, visible, m: ("consistent", pair[1]),
        ) as judge:
            self.args.public_priority_tiebreak = True
            first = priority.next_trial(
                self.db,
                "test",
                visible,
                self.now,
                compete.START,
                1,
                "frozen",
                break_tie=judge,
            )
            self.assertEqual(
                first,
                priority.next_trial(
                    self.db,
                    "test",
                    visible,
                    self.now,
                    compete.START,
                    2,
                    "new",
                    break_tie=judge,
                ),
            )
            judge.assert_called_once()
            seen = []

            def research(post, log, policy, **kwargs):
                seen.append((post.post.post_id, kwargs["trace_stage"]))
                return compete.Draft("NOT ENOUGH EVIDENCE")

            with patch("compete.time.time", return_value=self.now):
                for _ in range(3):
                    self.assertEqual(
                        compete.run_priority_search(
                            self.db, self.args, posts, research
                        ),
                        1,
                    )
            self.assertEqual(judge.call_count, 2)
        self.assertEqual(
            {arm for _, arm in seen[:2]},
            {"post_priority_extra/tie_fifo", "post_priority_extra/tie_ranked"},
        )
        for pid, arm in seen[:2]:
            self.assertEqual(int(pid) % 2, int(arm.endswith("ranked")))
        data = priority.metrics(self.db, compete.START, compete.END, self.now)[0][
            "extra_search"
        ]
        for arm in ("tie_fifo", "tie_ranked"):
            self.assertEqual(
                (
                    data[arm]["assigned"],
                    data[arm]["same_choice"],
                    data[arm]["comparison_consistent"],
                ),
                (1, 0, 1),
            )
        self.assertIn(
            seen[2][1], {"post_priority_extra/fifo", "post_priority_extra/ranked"}
        )

    def test_reader_disagreements_use_the_frozen_score_and_balance_by_fit(self):
        posts = [self.arrive(str(i), 2) for i in range(8)]
        visible = {p.post.post_id: p for p in posts}
        for i in range(8):
            self.db.execute(
                """INSERT INTO public_type_shadow(post,fit,model,weights,status,score,judged)
                   VALUES(?,?,'test','{}','scored',?,?)""",
                (
                    str(i),
                    "other" if i == 4 else "fit",
                    0.1 + 0.1 * (i % 2),
                    self.now + int(i == 7),
                ),
            )

        def reserve(fit):
            return priority.next_trial(
                self.db,
                "test",
                visible,
                self.now,
                compete.START,
                1,
                "frozen",
                reader_fit=fit,
            )

        arms = set()
        for i in (0, 2):
            first = reserve("fit")
            _, pid, arm, _, _ = first
            arms.add(arm)
            self.assertEqual(pid, str(i + (arm == "reader_ranked")))
            self.assertEqual(first, reserve("newer_fit"))
            priority.finish(self.db, pid, compete.Draft("NOT ENOUGH EVIDENCE"))
        self.assertEqual(arms, {"reader_fifo", "reader_ranked"})
        for _ in range(2):
            _, pid, arm, _, _ = reserve("fit")
            self.assertIn(arm, {"fifo", "ranked"})
            priority.finish(self.db, pid, compete.Draft("NOT ENOUGH EVIDENCE"))
        self.db.execute(
            "UPDATE public_type_shadow SET tag='no_claim' WHERE post IN ('1','3')"
        )
        for pid, at in (("1", self.now), ("3", self.now + 1)):
            self.db.execute(
                "INSERT OR REPLACE INTO public_media_posts VALUES(?,1,1,?)", (pid, at)
            )
        row = next(
            row
            for row in priority.metrics(
                self.db, compete.START, compete.END, self.now + 93 * 3600
            )
            if row["rule"] == "reader-claim-type/fit"
        )
        strata = row["reader_by_ranked_alternative"]
        self.assertEqual(
            set(strata), {"no_claim/original_attachment", "no_claim/unknown_attachment"}
        )
        for subgroup in strata.values():
            self.assertEqual(
                sum(arm.get("assigned", 0) for arm in subgroup.values()), 1
            )
        data = row["extra_search"]
        for arm in arms:
            self.assertEqual(data[arm]["same_choice"], 0)
            self.assertEqual(data[arm]["mature_assigned"], 1)
            self.assertEqual(data[arm]["crh_per_mature_slot_bounds"], [0, 0])
            self.assertIsNone(data[arm]["crh_per_mature_confirmed_note_bounds"])

    def test_quote_slot_uses_two_views_and_persists_the_assigned_choice(self):
        posts = [self.arrive(str(i), 2) for i in range(5)]
        for p in posts[1:]:
            p.quoted_post = p.post.model_copy(
                update={"text": "source " + p.post.post_id}
            )
        visible = {p.post.post_id: p for p in posts}
        self.args.public_quote_priority = True

        def grade(rows, model):
            return [
                3
                if int(row["text"].split()[-1]) % 2 == int("quoted_post_text" in row)
                else 1
                for row in rows
            ]

        def research(post, log, policy, **kwargs):
            return compete.Draft("NOT ENOUGH EVIDENCE")

        with patch.object(priority, "triage", side_effect=grade) as judge:
            first = priority.next_trial(
                self.db,
                "test",
                visible,
                self.now,
                compete.START,
                1,
                "frozen",
                compare_quotes=True,
            )
            self.assertEqual(judge.call_count, 2)
            self.assertEqual(
                first,
                priority.next_trial(
                    self.db,
                    "test",
                    visible,
                    self.now,
                    compete.START,
                    2,
                    "next",
                    compare_quotes=True,
                ),
            )
            with patch("compete.time.time", return_value=self.now):
                for _ in range(2):
                    self.assertEqual(
                        compete.run_priority_search(
                            self.db, self.args, posts, research
                        ),
                        1,
                    )
            self.assertEqual(judge.call_count, 4)
        trials = list(
            self.db.execute(
                "SELECT arm,pick,fifo,quote_control,ranked,outcome FROM public_priority_trials ORDER BY id"
            )
        )
        self.assertEqual({r[0] for r in trials}, {"quote_original", "quote_context"})
        for arm, pick, fifo, control, ranked, outcome in trials:
            self.assertNotEqual(control, ranked)
            self.assertEqual(fifo, ranked)
            self.assertEqual(pick, ranked if arm == "quote_context" else control)
            self.assertEqual(outcome, "NOT ENOUGH EVIDENCE")
        metrics = priority.metrics(self.db, compete.START, compete.END, self.now)[0][
            "extra_search"
        ]
        self.assertEqual(metrics["quote_original"]["same_choice"], 0)
        self.assertEqual(metrics["quote_context"]["assigned"], 1)
        with patch.object(priority, "triage", side_effect=ValueError):
            self.assertEqual(
                priority.quote_choice(("1", "2"), visible, "test", "2"),
                ("quote_unavailable", "2", "2"),
            )

    def test_first_gap_reader_slots_use_only_unretried_visible_main_decisions(self):
        posts = [self.arrive(str(i)) for i in range(11)]
        with patch("compete.time.time", return_value=self.now):
            for i, post in enumerate(posts):
                result = (
                    compete.Draft(
                        "NO NOTE NEEDED" if i == 5 else "NOT ENOUGH EVIDENCE"
                    ),
                    None,
                    None,
                    compete.Draft("skipped"),
                )
                key = "public/test/other" if i == 6 else "public/test"
                compete.remember(
                    self.db,
                    "public",
                    post,
                    rsi.Trial(1, "test", "", "", "quality"),
                    result,
                    key,
                )
                self.db.execute(
                    """INSERT INTO public_type_shadow(post,fit,model,weights,status,score,judged)
                       VALUES(?,?,'test','{}','scored',?,?)""",
                    (
                        str(i),
                        "other" if i == 2 else "fit",
                        0.1 + i / 100,
                        self.now + int(i == 3),
                    ),
                )
        self.db.execute(
            "INSERT INTO public_evidence_retry(post,generation,initial,arm,enrolled) VALUES('0',1,'gap','repeat',?)",
            (self.now,),
        )
        self.db.execute(
            "INSERT INTO submissions(mode,post,stage,at) VALUES('public','4','sending',?)",
            (self.now,),
        )
        # Simulate resuming an older writer. Only its ordinary completed decision in this model's generation counts.
        self.db.execute(
            "UPDATE public_post_priority SET first_outcome=NULL,first_gap_at=NULL WHERE post='7'"
        )
        log = self.args.log
        for mode, event, gen, reason in (
            ("test", "decision", 1, "NO NOTE NEEDED"),
            ("public", "post_priority_extra", 1, "NO NOTE NEEDED"),
            ("public", "decision", 999, "NO NOTE NEEDED"),
            ("public", "decision", 1, "DRAFT FAILED EVIDENCE CHECK"),
        ):
            priority.record(
                log,
                event=event,
                mode=mode,
                post_id="7",
                generation=gen,
                incumbent=reason,
                outcome="skipped",
            )
        priority.restore_first_outcomes(self.db, "test", self.now, log)
        self.assertEqual(
            self.db.execute(
                "SELECT first_outcome FROM public_post_priority WHERE post='7'"
            ).fetchone()[0],
            "DRAFT FAILED EVIDENCE CHECK",
        )

        visible = {p.post.post_id: p for p in posts if p.post.post_id != "1"}

        def assign(fit="fit"):
            return priority.next_trial(
                self.db,
                "test",
                visible,
                self.now,
                compete.START,
                1,
                "recipe",
                reader_fit=fit,
            )

        self.assertIsNone(assign("unused_fit"))
        first = assign()
        self.assertEqual(first, assign("new_fit"))
        self.assertEqual(first[1], "8" if first[2] == "gap_reader" else "7")
        priority.finish(self.db, first[1], compete.Draft("NOT ENOUGH EVIDENCE"))
        second = assign()
        self.assertEqual({first[2], second[2]}, set(priority.GAP_ARMS))
        self.assertEqual(second[1], "10" if second[2] == "gap_reader" else "9")
        priority.finish(self.db, second[1], compete.Draft("NOT ENOUGH EVIDENCE"))
        self.assertIsNone(assign())
        row = next(
            r
            for r in priority.metrics(
                self.db, compete.START, compete.END, self.now + 190 * 3600
            )
            if r["rule"] == "first-evidence-gap/fit"
        )
        for arm in priority.GAP_ARMS:
            self.assertEqual(row["extra_search"][arm]["same_choice"], 0)
            self.assertEqual(
                row["extra_search"][arm]["at_seven_days"]["mature_slots"], 1
            )

        self.db.execute(
            """INSERT INTO submissions(mode,post,stage,at,note_id,generation,arm,draft_digest,receipt_digest)
               VALUES('public',?,'confirmed',?,'1234',1,?,'sent','sent')""",
            (first[1], self.now, "post_priority_extra/" + first[2]),
        )
        self.db.execute(
            "INSERT INTO official_quality VALUES('public',?,1,'CRH',?)",
            (first[1], 72 * 3600),
        )

        def early_grade():
            stats = priority.metrics(
                self.db, compete.START, compete.END, self.now + 93 * 3600
            )
            return next(
                c for c in stats if c["rule"].startswith("first-evidence-gap/")
            )["extra_search"][first[2]]

        self.assertEqual(early_grade()["mature_unknown"], 1)
        quality.observe_receipt(
            self.db,
            {"id": "1234", "status": "NMR"},
            "public",
            first[1],
            73 * 3600,
            digest="sent",
        )
        self.assertEqual(early_grade()["mature_nmr"], 1)

    def test_singletons_from_different_pools_share_one_spare_search(self):
        posts = [self.arrive(str(i), 2) for i in range(4)]
        self.db.execute("DELETE FROM public_evidence_retry WHERE post IN ('0','3')")
        for i in range(4):
            pid = str(i)
            priority.remember_first_outcome(self.db, "test", pid, "NOT ENOUGH EVIDENCE")
            self.db.execute(
                """INSERT INTO public_type_shadow(post,fit,model,weights,status,score,judged)
                   VALUES(?,'fit','test','{}','scored',?,?)""",
                (pid, (i % 2) / 2, self.now + (i == 1)),
            )

        def reserve(visible, at, audit):
            return priority.next_trial(
                self.db,
                "test",
                visible,
                at,
                compete.START,
                1,
                "recipe",
                reader_fit="fit",
                audit=audit,
            )

        visible = {p.post.post_id for p in posts[:2]}
        audit = {}
        self.assertIsNone(reserve(visible, self.now, audit))
        self.assertEqual(
            (audit["route"], audit["visible_missing_forecast"]), ("no_eligible_pair", 1)
        )
        self.assertEqual(
            (audit["young_unresolved"], audit["visible_unresolved"]), (4, 2)
        )
        first = reserve(visible, self.now + 1, audit)
        self.assertEqual(audit["reader_preference"], "later")
        self.assertEqual(first[1], "1" if first[2] == "mixed_reader" else "0")
        self.assertEqual(first, reserve(visible, self.now + 2, audit))
        self.assertEqual(audit["route"], "resumed")
        priority.finish(self.db, first[1], compete.Draft("NOT ENOUGH EVIDENCE"))
        second = reserve({"2", "3"}, self.now + 3, audit)
        self.assertEqual({first[2], second[2]}, set(priority.MIXED_ARMS))
        self.assertEqual(second[1], "3" if second[2] == "mixed_reader" else "2")
        priority.finish(self.db, second[1], compete.Draft("NOT ENOUGH EVIDENCE"))
        self.assertIsNone(reserve(visible | {"2", "3"}, self.now + 4, {}))
        selected = next(
            r
            for r in priority.metrics(
                self.db, compete.START, compete.END, self.now + 190 * 3600
            )
            if r["rule"] == "mixed-evidence-gap/fit"
        )
        for arm in priority.MIXED_ARMS:
            cell = selected["extra_search"][arm]
            self.assertEqual(
                (
                    cell["assigned"],
                    cell["mature_assigned"],
                    cell["at_seven_days"]["mature_slots"],
                ),
                (1, 1, 1),
            )

    def test_reader_poll_denominators_ignore_disabled_and_distinguish_old_polls(self):
        def page(n, **kwargs):
            return {
                "event": "public_page",
                "at": "2026-12-06T10:00:00+00:00",
                "eligible": n,
                **kwargs,
            }

        enabled = {
            "event": "started",
            "model": "test",
            "public_reader_priority": True,
            "public_type_fit": "fit",
        }
        audit = {
            "route": "assigned",
            "reader_preference": "later",
            "young_unresolved": 3,
            "visible_unresolved": 2,
            "visible_missing_forecast": 0,
            "visible_missing_level": 0,
            "usable_retry": 1,
            "usable_first_gap": 1,
        }
        events = [
            page(5),
            enabled,
            {"event": "public_page", "at": "2026-12-11T07:19:25+00:00",
             "returned": 96, "selected": 0, "research_deferred": True},
            page(1),
            page(0, reader_allocation=audit),
            page(2, reader_allocation={"route": "no_spare_capacity"}),
            page(0, reader_allocation={"route": "resumed"}),
            {"event": "started"},
            page(7),
        ]
        (row,) = priority.allocation_checks(events, compete.START)
        self.assertEqual(
            (row["polls"], row["unaudited_polls"], row["pool_checks"]), (5, 2, 1)
        )
        self.assertEqual(row["assigned_reader_preference"], {"later": 1})
        self.assertEqual(row["fresh_candidates_per_poll"], {"0": 2, "1": 1, "2": 1, "unknown": 1})
        self.assertEqual(row["polls_with_off_page_candidates"], 1)

    def test_fetch_resumes_reserved_search_and_finds_eligible_gap_partner(self):
        posts = [self.arrive(str(i), 2) for i in range(4)]
        self.db.execute("DELETE FROM public_evidence_retry")
        for i in range(4):
            self.db.execute("INSERT INTO public_attempts VALUES(0,?,0)", (str(i),))
            priority.remember_first_outcome(
                self.db, "test", str(i), "NOT ENOUGH EVIDENCE"
            )
            self.db.execute(
                """INSERT INTO public_type_shadow(post,fit,model,weights,status,score,judged)
                   VALUES(?,'fit','test','{}','scored',?,?)""",
                (str(i), i / 10, self.now),
            )
        self.args.public_post_priority = self.args.public_reader_priority = True
        self.args.public_type_fit = ("fit", "test", "{}")
        self.args.public_corpus = False
        head = posts[:1]
        with (
            patch("compete.time.time", return_value=self.now),
            patch("compete.get_public_page", return_value=(posts[1:2], None)) as lookup,
        ):
            found = compete.recover_deferred_public_posts(
                self.db, self.args, head, "next", 100
            )
            self.assertEqual(found, posts[:2])
            lookup.assert_called_once_with(100, "next")
        _, pick, _, _, _ = priority.next_trial(
            self.db,
            "test",
            {"0", "1"},
            self.now,
            compete.START,
            1,
            "recipe",
            reader_fit="fit",
        )
        self.assertEqual(
            pick, next(x[1] for x in priority.pending_trials(self.db, "test", self.now))
        )
        with (
            patch("compete.time.time", return_value=self.now + 61),
            patch("compete.get_public_page", return_value=([posts[int(pick)]], None)),
        ):
            found = compete.recover_deferred_public_posts(
                self.db, self.args, posts[2:], "next", 100
            )
            self.assertIn(posts[int(pick)], found)

    def test_forecast_retry_uses_frozen_inputs_after_restart_and_keeps_first_pass_available(self):
        fit = ("fit", "test", json.dumps({k: 0.2 for k in type_shadow.TYPES}))
        def capture(pid):
            post = self.arrive(pid)
            type_shadow.capture(self.db, post, fit)
            self.db.commit()
            return post

        original = [capture(str(i)) for i in range(4)]
        path = self.root / "test.db"
        with patch.object(type_shadow.time, "time", return_value=self.now), patch.object(
            type_shadow, "classify", side_effect=ValueError
        ):
            type_shadow.score_one(path, self.args.log)
            self.assertFalse(type_shadow.pending(self.db))
        original[0].post.text = "later edit"
        type_shadow.capture(self.db, original[0], fit)
        capture("new")
        with patch.object(type_shadow.time, "time", return_value=self.now + 1), patch.object(
            type_shadow, "classify", return_value=["event"]
        ) as classify:
            type_shadow.score_one(path, self.args.log)
            self.assertEqual([r["text"] for r in classify.call_args.args[0]], ["original new"])
        with patch.object(type_shadow.time, "time", return_value=self.now + 60), patch.object(
            type_shadow, "classify", side_effect=[["event", "quantity", "rule"], RuntimeError]
        ) as classify:
            self.assertTrue(type_shadow.pending(self.db))
            type_shadow.score_one(path, self.args.log)
            self.assertEqual([r["text"] for r in classify.call_args.args[0]],
                             ["original 0", "original 1", "original 2"])
            type_shadow.score_one(path, self.args.log)
            self.assertFalse(type_shadow.pending(self.db))
        self.assertEqual(dict(self.db.execute(
            "SELECT status,count(*) FROM public_type_shadow GROUP BY status")), {"scored":4,"unavailable":1})
        self.assertEqual(self.db.execute(
            "SELECT count(*) FROM public_type_shadow WHERE original IS NOT NULL").fetchone()[0], 0)
        retry = type_shadow.metrics(self.db,compete.START,compete.END,self.now+62)[0]
        self.assertEqual(retry["scheduled_retries_by_current_status"], {"scored":3,"unavailable":1})

    def test_forecast_retry_expires_and_legacy_unavailable_stays_unknown(self):
        fit = ("fit", "test", json.dumps({k: 0.2 for k in type_shadow.TYPES}))
        with self.db:
            self.db.execute("ALTER TABLE public_type_shadow DROP COLUMN retry_at")
            self.db.execute("""INSERT INTO public_type_shadow(post,fit,model,weights,status)
                                 VALUES('legacy','fit','test','{}','unavailable')""")
        type_shadow.initialize(self.db)
        post=self.arrive("expiring")
        with self.db:
            type_shadow.capture(self.db,post,fit)
        path=self.root/"test.db"
        with patch.object(type_shadow.time,"time", return_value=self.now), patch.object(
            type_shadow,"classify",side_effect=ValueError
        ):
            type_shadow.score_one(path,self.args.log)
        with patch.object(type_shadow.time,"time", return_value=self.now+8*3600), patch.object(
            type_shadow,"classify"
        ) as classify:
            type_shadow.score_one(path,self.args.log)
            classify.assert_not_called()
        self.assertEqual([tuple(r) for r in self.db.execute(
            "SELECT post,status,original,score FROM public_type_shadow ORDER BY seq")],
            [("legacy","unavailable",None,None),("expiring","expired",None,None)])

    def test_type_forecasts_use_frozen_inputs_and_observed_outcomes(self):
        scores = {tag: {"score": 0.1} for tag in type_shadow.TYPES}
        scores["media"]["score"] = 0.2
        study = self.root / "study.json"
        study.write_text(
            json.dumps(
                {
                    "snapshot": "2026-12-06",
                    "offset": 1800,
                    "rule": type_shadow.RULE,
                    "model": "test",
                    "frozen_type_scores": scores,
                }
            )
        )
        fit = type_shadow.load_fit(study, "test")
        posts = [
            PostWithContext(
                post=Post(
                    post_id=pid,
                    author_id="a",
                    text=pid,
                    media=[],
                    created_at=datetime.fromtimestamp(self.now - 60, UTC),
                )
            )
            for pid in ("a", "b", "c", "d")
        ]
        compete.capture_public_head(self.db, posts, self.now, type_fit=fit)
        posts[0].post.text = "edited"
        compete.capture_public_head(
            self.db, posts, self.now + 1, type_fit=("changed", *fit[1:])
        )
        with (
            patch("public_type_shadow.time.time", return_value=self.now + 2),
            patch(
                "public_type_shadow.classify",
                return_value=["event", "media", "event", "media"],
            ) as judge,
        ):
            type_shadow.score_one(self.root / "test.db", self.args.log)
            self.assertEqual(
                [p["text"] for p in judge.call_args.args[0]], ["a", "b", "c", "d"]
            )
        self.assertFalse(type_shadow.pending(self.db))
        self.assertEqual(
            self.db.execute(
                "SELECT count(*) FROM public_type_shadow WHERE original IS NOT NULL"
            ).fetchone()[0],
            0,
        )
        for pid, at in (("b", self.now + 10), ("d", self.now + 1)):
            self.db.execute(
                "INSERT INTO submissions(mode,post,stage,at) VALUES('public',?,'confirmed',?)",
                (pid, at),
            )
            self.db.execute("INSERT INTO public_attempts VALUES(0,?,1)", (pid,))
            self.db.execute(
                "INSERT INTO official_quality VALUES('public',?,1,'CRH',?)",
                (pid, 72 * 3600),
            )
        data = type_shadow.metrics(
            self.db, compete.START, compete.END, self.now + 93 * 3600
        )[0]
        self.assertEqual(
            (data["switched"], data["previous_submission_or_unknown_time"]), (1, 1)
        )
        self.assertEqual(data["mature_selections"]["ranked"]["crh"], 1)
        self.assertEqual(data["mature_selections"]["fifo"]["crh"], 0)
        self.assertEqual(data["mature_selections"]["ranked"]["slots"], 2)

    def test_migrate_existing_extra_trial_preserves_assignment(self):
        self.db.execute("ALTER TABLE public_priority_trials DROP COLUMN tie_verdict")
        self.db.execute(
            """INSERT INTO public_priority_trials(model,rule,arm,fifo,ranked,pick,at,generation,policy)
                        VALUES('test',?,'ranked','a','b','b',?,1,'frozen')""",
            (priority.PRIORITY_RULE, self.now),
        )
        priority.initialize(self.db)
        priority.initialize(self.db)
        self.assertEqual(
            tuple(
                self.db.execute(
                    "SELECT arm,pick,policy,tie_verdict FROM public_priority_trials"
                ).fetchone()
            ),
            ("ranked", "b", "frozen", None),
        )
