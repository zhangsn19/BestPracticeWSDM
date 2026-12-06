import json
import time
from argparse import Namespace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import compete
import public_corpus
import quality
import rsi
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
        for arm in ("incumbent", "challenger"):
            for i in range(quality.TARGET):
                post = arm + str(i)
                self.db.execute(
                    "INSERT INTO quality_assignments VALUES(?,?,?,?,?,?,?)",
                    (trial.generation, "test", post, arm, "positive", time.time(), 1),
                )
                self.db.execute(
                    "INSERT INTO submissions(mode,post,generation,stage) VALUES('test',?,?,'confirmed')",
                    (post, trial.generation),
                )
                if arm == "challenger" and i == 0:
                    continue
                self.db.execute(
                    "INSERT INTO official_quality VALUES('test',?,1,NULL,0)", (post,)
                )
        compete.advance_quality(self.db, "fixture", "test", self.log)
        self.assertEqual(rsi.policy(self.db, "fixture").phase, "quality")
        self.db.execute("UPDATE quality_assignments SET at=?", (time.time(),))
        self.db.execute(
            "INSERT INTO official_quality VALUES('test','challenger0',1,NULL,0)"
        )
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

    def test_research_trial_resumes_and_preserves_prior_policy(self):
        media_id = '{"instruction": "", "use_request_suggestions": false, "use_attached_media": true}'
        first = rsi.policy(self.db, "fixture", compare_media=True)
        self.assertEqual(first.challenger, media_id)
        resume = rsi.policy(self.db, "fixture", compare_media=True, compare_research=True)
        self.assertEqual(first, resume)
        self.db.execute("UPDATE experiments SET phase='promoted'")
        second = rsi.policy(self.db, "fixture", compare_media=True, compare_research=True)
        self.assertEqual(second.incumbent, media_id)
        treatment = rsi.ResearchStrategy.decode(second.challenger)
        self.assertEqual(treatment, rsi.ResearchStrategy("", use_attached_media=True, separate_research=True))
        self.assertEqual(rsi.ResearchStrategy.decode(media_id).encode(), media_id)
        self.assertEqual(rsi.ResearchStrategy.decode("legacy hint"), rsi.ResearchStrategy("legacy hint"))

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
    @patch("compete.get_posts_eligible_for_notes", side_effect=RuntimeError("HTTP 403"))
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
