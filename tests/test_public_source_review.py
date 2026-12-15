import json
import runpy
from contextlib import chdir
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

    def lookup(self, elapsed, head=(), db=None):
        self.args.public_corpus = False
        self.args.public_source_review = True
        with patch("compete.time.time", return_value=self.now + elapsed):
            return compete.recover_deferred_public_posts(
                db or self.db, self.args, list(head), "second", 100
            )

    @patch("compete.get_public_page")
    def test_off_head_review_obeys_four_hour_publication_deadline(self, feed):
        compete.save(self.db, "public_max_post_age_hours", 4)
        self.insert("expired", age=4 * 3600)
        self.lookup(0)
        feed.assert_not_called()
        fresh = self.insert("young", age=3 * 3600)
        feed.return_value = ([fresh], None)
        self.assertEqual(self.lookup(0), [fresh])
        feed.assert_called_once()

    def test_quota_ranking_reuses_only_the_same_recent_followup_page(self):
        young = self.insert("young")
        self.args.public_research_on_quota = True
        self.args.posts = 100
        with patch("compete.get_public_page", return_value=([young], None)) as recovered:
            self.assertEqual(self.lookup(0), [young])
            recovered.assert_called_once()
        cached = self.args.public_followup_page
        for cursor, age, expected in (("second", 5, [young]), ("different", 5, []), ("second", 31, [])):
            with self.subTest(cursor=cursor, age=age), patch("public_quota.get_public_page", return_value=([], None)) as api:
                self.args.public_followup_page = cached
                compete.save(self.db, "next_public_quota_page", 0)
                self.assertEqual(compete.public_quota.next_page_candidates(
                    self.db, self.args, cursor, self.now + age), expected)
                self.assertEqual(api.call_count, int(not expected))

    @patch("compete.get_public_page", return_value=([], None))
    def test_off_head_misses_space_optional_checks_until_last_five_minutes(self, feed):
        post = self.insert("old", age=review.LIMIT - 1200)
        for elapsed in (0, 60, 180, 420, 720, 900, 960):
            self.lookup(elapsed)
            count = feed.call_count
            with rsi.connect(self.folder / "writer.db") as reopened:
                self.lookup(elapsed + 59, db=reopened)
                self.assertEqual(feed.call_count, count)
            if elapsed in (60, 180, 420, 720):
                self.lookup(elapsed + 61)
                self.assertEqual(feed.call_count, count)
        self.assertEqual(feed.call_count, 7)
        self.assertEqual(self.lookup(961, [post]), [post])
        self.assertEqual(compete.setting(self.db, "public_source_review_page_misses"), {})
        self.lookup(1030)
        self.lookup(1200)
        self.assertEqual(feed.call_count, 8)
        self.assertEqual(compete.setting(self.db, "public_source_review_page_misses"), {})

    @patch("compete.get_public_page", return_value=([], None))
    def test_fresh_work_recovers_a_waiting_review_on_the_same_page(self, feed):
        old = self.insert("old")
        self.lookup(0)
        self.lookup(60)
        self.lookup(120)
        self.assertEqual(feed.call_count, 2)
        fresh = old.model_copy(deep=True)
        fresh.post.post_id = "fresh"
        self.db.execute(
            "INSERT INTO public_feed_impressions VALUES('fresh',?,?,NULL)",
            (self.now + 122, self.now + 100),
        )
        feed.return_value = ([old, fresh], "third")
        self.assertEqual(self.lookup(122), [old, fresh])
        self.assertEqual(feed.call_count, 3)
        self.assertEqual(compete.setting(self.db, "public_source_review_page_misses"), {})
        events = [json.loads(line) for line in self.args.log.read_text().splitlines()]
        self.assertEqual(events[-2]["event"], "public_deferred_lookup_deferred")
        self.assertEqual((events[-1]["waiting_reviews"], events[-1]["recovered_reviews"],
                          events[-1]["found_still_listed"]), (1, 1, 2))

    @patch("compete.get_public_page", return_value=([], None))
    def test_new_and_reserved_reviews_are_due_and_api_errors_do_not_count_as_misses(self, feed):
        self.insert("old")
        self.lookup(0)
        self.lookup(60)
        self.insert("new")
        feed.side_effect = RuntimeError("X returned HTTP 429")
        self.lookup(120)
        state = compete.setting(self.db, "public_source_review_page_misses")
        self.assertEqual(set(state), {"old"})
        self.assertEqual(state["old"]["probe_at"], self.now + 180)
        self.lookup(1019)
        self.assertEqual(feed.call_count, 3)
        feed.side_effect = None
        self.lookup(1020)
        self.assertEqual(feed.call_count, 4)
        parents = review.candidates(self.db, "model", self.now + 1020)
        review.assign(self.db, "model", parents["old"], self.now + 1020, compete.START)
        self.lookup(1080)
        self.assertNotIn("old", compete.setting(self.db, "public_source_review_page_misses"))
        self.lookup(1140)
        self.assertEqual(feed.call_count, 6)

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

    @patch("public_source_review.review_claims", new=Mock(return_value="supported"))
    def test_final_review_distinguishes_unavailable_sources_from_unsupported_text(self):
        post = self.insert("11")
        note = ProposedMisleadingNote(post_id="11", note_text="A claim. https://example.org/doc",
                                      misleading_tags=["factual_error"])
        with patch.object(review, "get_original_for_review", return_value=post):
            def verify(*args, page_actions, material_review, **kwargs):
                if opened:
                    page_actions.append("https://example.org/doc")
                material_review["relation"] = "direct_evidence" if supported else "background_only"
                return supported
            for opened, supported, expected in ((False, True, "retry"), (True, False, "withhold"),
                                                (True, True, "approved")):
                with patch.object(review, "_verify_note", side_effect=verify):
                    audit = {}
                    self.assertEqual(review.review_for_public_send(note, [], audit), expected)
                    self.assertEqual(audit["all_citations_checked"], opened)
        post.post.attachment_count = 1
        with (patch.object(review, "get_original_for_review", return_value=post),
              patch.object(review, "verify_positive") as verifier):
            audit = {}
            self.assertEqual(review.review_for_public_send(note, [], audit), "withhold")
            self.assertEqual(audit["reason"], "public_text_only")
            verifier.assert_not_called()

    def test_manually_invoked_public_writers_also_withhold_unverified_text(self):
        import iterate
        import main

        post = self.insert("11")
        post.post.created_at = datetime.now(UTC)
        note = ProposedMisleadingNote(post_id="11", note_text="Proposed. https://example.org",
                                      misleading_tags=["factual_error"])
        result = SimpleNamespace(note=note, context_description=None, error=None, refusal=None)
        with (patch.object(review, "review_for_public_send", return_value="withhold") as gate,
              patch.object(iterate, "get_posts_eligible_for_notes", return_value=[post]),
              patch.object(iterate, "research_post_and_write_note", return_value=result),
              patch.object(iterate, "evaluate", return_value=1),
              patch.object(iterate, "submit_note") as first,
              patch.object(main, "research_post_and_write_note", return_value=result),
              patch.object(main, "submit_note") as second):
            self.assertFalse(iterate.publish_when_admitted(self.args.log, 1, set()))
            main._worker(post, test_mode=False)
            first.assert_not_called()
            second.assert_not_called()
            main._worker(post, dry_run=True, test_mode=False)
            self.assertEqual(gate.call_count, 2)

    @patch("public_source_review.review_claims", new=Mock(return_value="supported"))
    def test_final_reviewer_uses_only_readable_pdf_from_configured_domain(self):
        post = self.insert("12")
        url = "https://known.org/report.pdf"
        note = ProposedMisleadingNote(post_id="12", note_text="The statement specifies recipients. " + url,
                                      misleading_tags=["factual_error"])
        record = {"url": url, "pages": [{"page": 2, "text": "Regional providers."}]}
        with (patch.object(review, "get_original_for_review", return_value=post),
              patch.object(review, "short_pdf_record", return_value=record) as read,
              patch.object(review, "_verify_note", return_value=True) as verify):
            self.assertEqual(review.review_for_public_send(note, set(), {}), "retry")
            read.assert_not_called()
            audit = {}
            self.assertEqual(review.review_for_public_send(note, {"known.org"}, audit), "approved")
            self.assertEqual(verify.call_args.kwargs["source_records"], [record])
            self.assertEqual(audit["direct_records"], [url])
            read.return_value = None
            self.assertEqual(review.review_for_public_send(note, {"known.org"}, {}), "retry")

    def test_refill_uses_current_final_review_hosts_before_handoff(self):
        runtime = self.folder / ".run"
        runtime.mkdir()
        (runtime / "competition.sqlite3").symlink_to(self.folder / "writer.db")
        url = "https://known.org/report.pdf#page=2"
        record = {"url": url, "type": "PDF", "pages": [{"page": 2, "text": "Regional providers."}]}
        for pid, hosts in (("12", []), ("13", ["known.org"])):
            with self.subTest(hosts=hosts):
                post = self.insert(pid)
                note = ProposedMisleadingNote(post_id=pid, note_text="Regional providers. " + url,
                                              misleading_tags=["factual_error"])

                def research(*args):
                    compete.save(self.db, "public_review_publisher_hosts", hosts)
                    return Draft("positive", note, 0.1), "gateway_pages"

                with (chdir(self.folder),
                      patch("time.time", return_value=self.now),
                      patch("time.sleep", side_effect=SystemExit),
                      patch("public_quota.quota", return_value={"remaining_quota": 1, "can_write_notes": True}),
                      patch("cnapi.get_api_eligible_posts.get_eligible_page", return_value=([post], None)),
                      patch("cnapi.get_api_eligible_posts.get_original_for_review", return_value=post),
                      patch("note_writer.llm_util.get_grok_search_json_response", return_value={"ids": [pid]}),
                      patch("public_quota.study", side_effect=research),
                      patch.object(review, "get_original_for_review", return_value=post),
                      patch.object(review, "short_pdf_record", return_value=record) as pdf,
                      patch.object(review, "_verify_note", return_value=True),
                      patch.object(review, "review_claims", return_value="supported"),
                      self.assertRaises(SystemExit)):
                    runpy.run_module("refill_until_full", run_name="__main__")
                row = self.db.execute("SELECT stage FROM submissions WHERE post=?", (pid,)).fetchone()
                self.assertEqual(row[0] if row else None, "ready" if hosts else None)
                self.assertEqual(pdf.call_count, int(bool(hosts)))
                events = map(json.loads, (runtime / "refill-until-full.jsonl").read_text().splitlines())
                event, = (e for e in events if e["event"] == "public_refill_review" and e["post_id"] == pid)
                self.assertEqual(event["verdict"], "approved" if hosts else "retry")

    def test_refill_resumes_failed_deep_page_after_refreshing_feed_head(self):
        runtime = self.folder / ".run"
        runtime.mkdir()
        (runtime / "competition.sqlite3").symlink_to(self.folder / "writer.db")
        post = self.insert("12")
        sleeps = [None, None, SystemExit]
        pages = [
            ([post], "second"), ([], "third"), ([], "fourth"),
            ConnectionError, ConnectionError,
            ([post], "new-second"), ([], "new-third"), ([], None),
        ]
        with (chdir(self.folder),
              patch("time.time", return_value=self.now),
              patch("time.sleep", side_effect=sleeps),
              patch("public_quota.quota", return_value={"remaining_quota": 13, "can_write_notes": True}),
              patch("cnapi.get_api_eligible_posts.get_eligible_page", side_effect=pages) as feed,
              patch("note_writer.llm_util.get_grok_search_json_response", return_value={"ids": []}),
              self.assertRaises(SystemExit)):
            runpy.run_module("refill_until_full", run_name="__main__")
        self.assertEqual(
            [call.args[1] for call in feed.call_args_list],
            [None, "second", "third", "fourth", "fourth", None, "new-second", "fourth"],
        )

    def test_material_review_requires_evidence_addressing_the_same_claim(self):
        post = self.insert("10")
        url = "https://example.org/meeting"
        note = ProposedMisleadingNote(post_id="10", note_text="Details. " + url,
                                      misleading_tags=["factual_error"])
        for relation, finding, supported, expected in (
            ("silence_only", "The overview does not name the guest.", True, False),
            ("background_only", "The meeting took place on Monday.", True, False),
            ("unresolved", "", False, False),
            ("complete_record", "The complete signed attendance roll lists three other guests.", True, True),
            ("direct_evidence", "", True, False),
            ("documented_limitation", "Investigators checked the footage and could not identify the guest.", True, True),
            ("direct_evidence", "The witness identified the guest.", False, False),
        ):
            with self.subTest(relation=relation, finding=finding, supported=supported):
                def respond(prompt, schema, *, page_actions, **kwargs):
                    page_actions.append(url)
                    self.assertIn("cited_finding", schema["required"])
                    return dict(target_claim="Who attended the meeting", cited_finding=finding,
                                relation=relation, supported=supported)

                with patch("note_writer.write_note.get_grok_search_json_response", side_effect=respond):
                    audit = {}
                    self.assertEqual(bool(review.verify_positive(post, note, set(), audit=audit)), expected)
                    self.assertEqual(audit, dict(relation=relation, all_citations_checked=True, supported=expected,
                                                 target_claim="Who attended the meeting", cited_finding=finding))

    @patch("public_source_review.review_for_public_send", new=Mock(return_value="approved"))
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
