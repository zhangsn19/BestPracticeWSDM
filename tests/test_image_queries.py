import json
from argparse import Namespace
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import compete
import public_evidence_retry as retry
import public_image_query as query
import replay_image_queries as replay
import rsi
import rsi_feedback
from data_models import Media, Post, PostWithContext, ProposedMisleadingNote
from note_writer.write_note import research_post_and_write_note


class ImageQueryTests(TestCase):
    def setUp(self):
        self.now = compete.START - 3000
        image = Media(
            media_key="poster",
            media_type="video",
            preview_image_url="https://pbs.twimg.com/media/test.jpg",
        )
        self.post = PostWithContext(
            post=Post(
                post_id="123",
                author_id="42",
                created_at=datetime.fromtimestamp(self.now - 3000, UTC),
                text="The station opens tomorrow.",
                media=[image],
            )
        )
        self.url = "https://town.example/opening"
        self.draft = "The timetable gives a different opening date. " + self.url

    def test_quality_image_retry_keeps_assignments_and_checks_citation_routes(
        self,
    ):
        with (
            TemporaryDirectory() as tmp,
            ExitStack() as connections,
            patch("compete.time.time", return_value=self.now),
        ):
            root = Path(tmp)
            db = rsi.connect(root / "writer.db")
            connections.callback(db.close)
            compete.initialize(db)
            trial = replace(rsi.policy(db, "fixture", mode="public"), phase="quality")
            posts = []
            for i, initial in enumerate(
                [
                    *retry.OUTCOMES,
                    "NO NOTE NEEDED",
                    retry.OUTCOMES[1],
                    retry.OUTCOMES[1],
                ]
            ):
                original = self.post.post.model_copy(update={"post_id": str(i)})
                if i == 3:
                    original.media = []
                post = self.post.model_copy(update={"post": original})
                posts.append(post)
                db.execute(
                    "INSERT INTO public_feed_impressions VALUES(?,?,?,10)",
                    (str(i), self.now, original.created_at.timestamp()),
                )
                compete.remember(
                    db,
                    "public",
                    post,
                    trial,
                    (compete.Draft(initial), None, None, compete.Draft("skipped")),
                    assignment="challenger",
                    quality_image_retry=True,
                )
            pending = retry.pending_quality_images(db, trial.model, self.now)
            arms = {p: arm for p, _, arm, _ in pending}
            self.assertEqual(set(arms), {"0", "1", "4"})
            self.assertFalse(
                retry.pending_quality_images(db, trial.model, self.now + 8 * 3600)
            )

            def research(post, log, policy, **kwargs):
                pid = post.post.post_id
                self.assertEqual(policy, query.policies_for(trial.incumbent)[arms[pid]])
                note = ProposedMisleadingNote(
                    post_id=pid, note_text=self.draft, misleading_tags=[]
                )
                links = (self.url,) if pid == "0" else ("https://unrelated.example/",)
                return compete.Draft(
                    "positive",
                    note,
                    0.25,
                    True,
                    research_urls=links,
                    all_citations_opened=pid == "4",
                )

            flush = Mock()

            def run(visible):
                return retry.run(
                    db,
                    trial.model,
                    visible,
                    3,
                    root / "events",
                    research,
                    flush,
                    compete.START,
                    compete.END,
                    quality_images=True,
                )

            self.assertEqual(run([]), 0)
            self.assertEqual(run(posts), 3)
            self.assertEqual(run(posts), 0)
            self.assertEqual(flush.call_count, 2)
            self.assertEqual(
                dict(db.execute("SELECT post,outcome FROM public_evidence_retry")),
                {"0": "positive", "1": "NO CHECKED CITATION", "4": "positive"},
            )
            db.execute(
                "UPDATE submissions SET stage='confirmed',note_id='99',receipt_digest=draft_digest"
            )
            digest = sha256(self.draft.encode()).hexdigest()
            retry.observe_rating(db, "0", "other text", 73 * 3600, "CRH")
            retry.observe_rating(db, "0", digest, 73 * 3600, "NMR")
            rows = retry.results(db, compete.START, compete.END, self.now + 73 * 3600)
            self.assertTrue(
                all(
                    r["serving_sample"] == "quality_challenger"
                    and r["comparison"] == "quality_image_query"
                    for r in rows
                )
            )
            self.assertEqual(sum(r.get("exact_nmr_at_72h", 0) for r in rows), 1)
            self.assertEqual(sum(r["confirmed"] for r in rows), 2)
            self.assertTrue(
                all(r["citation_policy"] == "planner_or_verifier" for r in rows)
            )
            self.assertEqual(sum(r["positive_via_verifier_pages"] for r in rows), 1)
            # Only an old rejection can receive this fresh check. Preserve its original arm and decision.
            args = Namespace(model=trial.model, log=root / "events")
            self.assertEqual(query.legacy_citation_cases(db, trial.model, self.now), {})
            db.execute(
                "UPDATE public_evidence_retry SET citation_policy=NULL,outcome='NO RETRIEVED CITATION' WHERE post='1'"
            )
            with patch("compete.flush") as send:
                self.assertEqual(
                    compete.recheck_image_query(
                        db, args, [], research, legacy_citation=True
                    ),
                    0,
                )
                self.assertEqual(
                    compete.recheck_image_query(
                        db, args, posts, research, legacy_citation=True
                    ),
                    1,
                )
                self.assertEqual(
                    compete.recheck_image_query(
                        db, args, posts, research, legacy_citation=True
                    ),
                    0,
                )
                send.assert_not_called()
            self.assertEqual(
                db.execute(
                    "SELECT outcome FROM public_evidence_retry WHERE post='1'"
                ).fetchone()[0],
                "NO RETRIEVED CITATION",
            )
            original = compete.quality.summary(db, trial.generation, "public")[
                "challenger"
            ]
            self.assertEqual((original["assigned"], original["reserved"]), (5, 0))

    def test_open_actions_must_cover_every_final_citation_on_a_verified_draft(self):
        second = "https://town.example/calendar?year=2026"
        note = ProposedMisleadingNote(
            post_id=self.post.post.post_id,
            note_text=self.draft + " (" + second + ").",
            misleading_tags=[],
        )
        result = Mock(note=note, error=None)
        with TemporaryDirectory() as tmp, patch("compete.evaluate", return_value=0.5):
            for opened, expected in [
                ([self.url], False),
                ([self.url, second + "#dates"], True),
                ([self.url, second.replace("2026", "2025")], False),
            ]:

                def research(item, opened=opened, **kwargs):
                    kwargs["verification_actions"].extend(opened)
                    return result

                with patch(
                    "compete.research_post_and_write_note", side_effect=research
                ):
                    self.assertEqual(
                        compete.assess(
                            self.post, Path(tmp) / "events"
                        ).all_citations_opened,
                        expected,
                    )

    @patch("note_writer.write_note.get_grok_search_json_response")
    def test_images_only_affect_query_planner_when_writer_media_is_fixed(self, model):
        base = rsi.ResearchStrategy("Check the timetable.")
        policies = query.policies_for(base.encode())
        self.assertNotIn("image_query", policies["text_plan"])
        for arm, encoded in policies.items():
            strategy = rsi.ResearchStrategy.decode(encoded)
            model.reset_mock()
            model.side_effect = [
                {"queries": ["station opening original timetable"]},
                {"url": self.url, "finding": "opening date"},
                {
                    "decision": "WRITE NOTE",
                    "note_text": self.draft,
                    "misleading_tags": ["factual_error"],
                },
                {"supported": True},
            ]
            counts = {}
            result = research_post_and_write_note(
                self.post,
                search_recipe=strategy.search_recipe,
                use_attached_media=strategy.use_attached_media,
                image_query=strategy.image_query,
                query_counts=counts,
            )
            self.assertEqual(result.note.note_text, self.draft)
            planner, search, writer, verify = model.call_args_list
            self.assertEqual(bool(planner.kwargs.get("images")), arm == "image_plan")
            self.assertEqual(counts.get("planner_images", 0), int(arm == "image_plan"))
            self.assertFalse(planner.kwargs["search"])
            self.assertFalse(search.kwargs.get("images"))
            self.assertEqual(writer.kwargs["images"], verify.kwargs["images"])
            self.assertTrue(writer.kwargs["images"])
        with patch(
            "rsi_feedback.get_grok_search_json_response",
            return_value={
                "dimension": "image_query",
                "change": "on",
                "hypothesis": "Read the publishing body from the screenshot.",
            },
        ):
            encoded, dimension, _ = rsi_feedback.design(
                base, {base}, [], {}, {}, [], compare_media=True
            )
            self.assertEqual(dimension, "image_query")
            self.assertTrue(rsi.ResearchStrategy.decode(encoded).image_query)

    def test_freshness_and_previously_completed_public_gaps(self):
        ids = ["123", "older", "excluded", "submitted", "noevidence", "noimage"]
        posts = []
        for pid in ids:
            item = self.post.model_copy(deep=True)
            item.post.post_id = pid
            if pid == "older":
                item.post.created_at = datetime.fromtimestamp(self.now - 8 * 3600, UTC)
            if pid == "noimage":
                item.post.media = []
            posts.append(item)
        events = [
            {
                "event": "draft_attempt",
                "mode": "public",
                "stage": "initial",
                "post_id": p,
                "outcome": "NO NOTE NEEDED"
                if p == "noevidence"
                else "NOT ENOUGH EVIDENCE",
            }
            for p in ids
        ]
        groups, counts, _ = replay.select(
            posts, events, set(ids) - {"submitted"}, {"excluded"}, self.now, 3
        )
        self.assertEqual(counts, {"under_eight_hours": 1, "older": 1})
        self.assertEqual(groups["under_eight_hours"][0].post.post_id, "123")

    @patch("compete.submit_note", return_value={"data": {"id": "999"}})
    @patch("public_source_review.review_for_public_send", new=Mock(return_value="approved"))
    def test_recheck_requires_two_verified_prechecks_and_keeps_assignment_attribution(
        self, submit
    ):
        with TemporaryDirectory() as tmp, ExitStack() as connections:
            root = Path(tmp)
            db = rsi.connect(root / "db")
            connections.callback(db.close)
            compete.initialize(db)
            model = "test-image"
            with db:
                db.execute(
                    "INSERT INTO experiments(generation,model,mode,incumbent,challenger,phase) VALUES(1,?,'public','','other','quality')",
                    (model,),
                )
                db.execute(
                    "INSERT INTO public_feed_impressions VALUES('123',?,?,1)",
                    (self.now, self.now - 3000),
                )
                db.execute("INSERT INTO public_attempts VALUES(0,'123',0)")
                db.execute(
                    "INSERT INTO work VALUES(?,'123',NULL)", ("public/" + model,)
                )
                db.execute(
                    "INSERT INTO quality_assignments VALUES(1,'public','123','challenger','skipped',?,0)",
                    (self.now - 10,),
                )
            policies = query.policies_for("")
            hashes = {
                a: sha256(p.encode()).hexdigest()[:12] for a, p in policies.items()
            }
            begin = {
                "event": query.STUDY + "_start",
                "model": model,
                "parent_generation": 1,
                "selected_posts": {"under_eight_hours": ["123"]},
                "policy_ids": hashes,
            }
            pair = {
                "event": query.STUDY + "_pair",
                "post_id": "123",
                "arms": {
                    a: {
                        "outcome": "positive",
                        "verified_citing_returned_url": a == "image_plan",
                    }
                    for a in query.ARMS
                },
            }
            done = {
                "event": query.STUDY + "_result",
                "model": model,
                "parent_generation": 1,
                "groups": {"under_eight_hours": {"selected": 1}},
            }
            evidence = [
                {
                    "event": "draft_attempt",
                    "mode": "public",
                    "stage": query.STUDY + "/" + arm,
                    "outcome": "positive",
                    "verified": True,
                    "draft_hash": "a" * 64,
                    "policy_id": hashes[arm],
                    "score": 0.3,
                    "post_id": "123",
                }
                for arm in query.ARMS
            ]
            log = root / "sample"

            def restore(rows):
                log.write_text("".join(json.dumps(r) + "\n" for r in rows))
                return query.inputs(db, model, log)

            self.assertEqual(restore([begin, evidence[0], pair, done]), {})
            cases = restore([begin, *evidence, pair, done])
            self.assertEqual(cases, {"123": (1, policies["image_plan"])})
            args = Namespace(model=model, image_query_cases=cases, log=root / "events")
            note = ProposedMisleadingNote(
                post_id="123", note_text=self.draft, misleading_tags=["factual_error"]
            )
            with (
                patch("compete.time.time", return_value=self.now),
                patch("compete.assess") as assess,
            ):
                assess.return_value = compete.Draft(
                    "positive", note, 0.8, True, research_urls=(self.url,)
                )
                self.assertEqual(
                    compete.recheck_image_query(db, args, [self.post], assess), 1
                )
                self.assertEqual(
                    compete.recheck_image_query(db, args, [self.post], assess), 0
                )
                self.assertTrue(
                    assess.call_args.kwargs["trace_stage"].startswith(query.RECHECK)
                )
                self.assertEqual(assess.call_args.args[2], policies["image_plan"])
                submit.assert_called_once_with(note, test_mode=False)
            self.assertEqual(
                tuple(
                    db.execute(
                        "select outcome,generated from quality_assignments"
                    ).fetchone()
                ),
                ("skipped", 0),
            )
            self.assertEqual(
                compete.quality.summary(db, 1, "public")["challenger"]["reserved"], 0
            )
            self.assertEqual(
                tuple(db.execute("select note_id,arm from submissions").fetchone()),
                ("999", query.RECHECK + "/image_plan"),
            )
            self.assertEqual(
                compete.replay_recheck.public_revision_results(db, query.RECHECK)[
                    "confirmed_notes"
                ],
                1,
            )
