import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import compete
import public_evidence_retry
import public_media
import replay_public_media
import rsi
import rsi_feedback
from cnapi.get_api_eligible_posts import _parse_individual_post
from data_models import Media, PostWithContext


class PublicMediaTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)
        self.log = path / "trace.jsonl"
        self.db = rsi.connect(path / "writer.db")
        self.addCleanup(self.db.close)
        compete.initialize(self.db)

    def context(self, pid, keys=()):
        item = {
            "id": pid,
            "author_id": "1",
            "created_at": "2026-01-01T00:00:00Z",
            "text": "Fixture",
        }
        if keys:
            item["attachments"] = {"media_keys": keys}
        return PostWithContext(post=_parse_individual_post(item, {}, {}))

    def arrival(self, p, seen):
        self.db.execute(
            "INSERT INTO public_feed_impressions VALUES(?,?,?,NULL)",
            (p, seen, seen - 60),
        )

    @patch("replay_public_media.assess")
    @patch("replay_public_media.get_public_page")
    def test_replay_cohort_excludes_submissions_prior_selections_and_expired_posts(
        self, page, assess
    ):
        trial = rsi.policy(self.db, "fixture", mode="public")
        now = datetime.now(UTC)
        items = []
        for pid in (
            "eligible1",
            "eligible2",
            "sent",
            "old",
            "excluded",
            "baseline",
            "no_image",
            "off_page",
        ):
            x = self.context(pid)
            x.post.created_at = now
            if pid != "no_image":
                x.post.media = [
                    Media(
                        media_key="1",
                        media_type="photo",
                        url="https://pbs.twimg.com/media/p",
                    )
                ]
            if pid != "off_page":
                items.append(x)
            if pid == "baseline":
                continue
            self.arrival(pid, now.timestamp() - (9 * 3600 if pid == "old" else 0))
            self.db.execute(
                """INSERT INTO public_evidence_retry(post,generation,initial,arm,enrolled,outcome)
                 VALUES(?,?,?,'repeat',?,?)""",
                (
                    pid,
                    trial.generation,
                    public_evidence_retry.OUTCOMES[0],
                    now.timestamp(),
                    public_evidence_retry.OUTCOMES[1],
                ),
            )
        self.db.execute(
            "INSERT INTO submissions(mode,post,stage) VALUES('public','sent','sending')"
        )
        page.return_value = (items, None)
        old = self.log.parent / "prior"
        old.write_text(
            json.dumps(
                {"event": "public_media_replay_start", "selected_posts": ["excluded"]}
            )
            + "\n"
        )

        def outcome(post, log, strategy, *, mode, trace_stage):
            self.assertEqual(mode, "public")
            self.assertEqual(
                rsi.ResearchStrategy.decode(strategy).use_attached_media,
                trace_stage.endswith("/images"),
            )
            return (
                compete.Draft("positive", generated=True)
                if trace_stage.endswith("/images")
                else compete.Draft("NOT ENOUGH EVIDENCE")
            )

        assess.side_effect = outcome
        log = self.log.parent / "replays/public-media-fixture.jsonl"
        with patch("compete.submit_note") as send:
            report = replay_public_media.run(
                self.db, "fixture", log, workers=1, exclude=[old]
            )
            send.assert_not_called()
        self.assertEqual(
            [
                call.kwargs["trace_stage"].split("/")[-1]
                for call in assess.call_args_list
            ],
            ["text", "images", "images", "text"],
        )
        self.assertEqual(
            (report["wins"], report["selected"], report["arm_drafted"]),
            (2, 2, {"images": 2, "text": 0}),
        )
        read = rsi_feedback.public_media_replays(self.log.parent)
        self.assertEqual(len(read), 1)
        self.assertNotIn("eligible1", json.dumps(read))
        self.assertEqual(read[0]["comparable"], 2)
        with patch("compete.get_notes_written", return_value=[]):
            receipts = compete.sync(self.db, self.log, "public")
        self.assertEqual(receipts["public_media_replays"], read)
        memory = self.log.parent / "skill" / "feedback.md"
        rsi_feedback.write_skill_memory(memory, self.db, "fixture", [], "public", receipts)
        self.assertIn("positive prechecks were 0 with text and 2 with images", memory.read_text())
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM submissions").fetchone()[0], 1
        )

    @patch("rsi_feedback.get_grok_search_json_response")
    def test_formal_designer_can_choose_images_with_capability_and_paired_feedback(
        self, design
    ):
        earlier = rsi.policy(self.db, "fixture", compare_media=True)
        rsi.observe(self.db, earlier, "a", "nonpositive", "positive")
        self.db.execute("UPDATE experiments SET phase='retained'")
        start = rsi.policy(self.db, "fixture", mode="public")
        self.db.execute(
            "UPDATE experiments SET phase='retained' WHERE generation=?",
            (start.generation,),
        )
        design.return_value = {
            "dimension": "use_attached_media",
            "change": "on",
            "hypothesis": "Inspect the original and its context to select relevant sources.",
        }
        with self.assertRaises(ValueError):
            rsi.policy(self.db, "fixture", learning_mode="public")
        self.assertNotIn(
            "use_attached_media",
            design.call_args.args[1]["properties"]["dimension"]["enum"],
        )
        next_trial = rsi.policy(
            self.db, "fixture", learning_mode="public", compare_media=True
        )
        self.assertTrue(
            rsi.ResearchStrategy.decode(next_trial.challenger).use_attached_media
        )
        self.assertEqual(next_trial.incumbent, start.incumbent)
        self.assertIn(
            "use_attached_media",
            design.call_args.args[1]["properties"]["dimension"]["enum"],
        )
        history = rsi.media_trial_history(self.db, "fixture")
        self.assertEqual(history[-1]["mode"], "test")
        self.assertEqual(history[-1]["screen"]["wins"], 1)
        self.assertIn("paired_media_trials", design.call_args.args[0])
        self.assertEqual(
            next_trial,
            rsi.policy(self.db, "fixture", learning_mode="public", compare_media=True),
        )

    def test_key_without_expansion_quote_first_observation_and_unknown(self):
        missing = self.context("missing", ["unexpanded"])
        self.assertEqual(missing.post.attachment_count, 1)
        quoted = self.context("quoted")
        quoted.quoted_post = self.context("source").post
        quoted.quoted_post.media = [
            Media(
                media_key="1",
                media_type="photo",
                url="https://pbs.twimg.com/media/photo",
            )
        ]
        unknown = self.context("unknown")
        unknown.post.attachment_count = None
        rows = [missing, quoted, unknown, self.context("baseline")]
        for pid in ("missing", "quoted", "unknown"):
            self.arrival(pid, 100)
        public_media.capture(self.db, rows, 110)
        public_media.capture(
            self.db, [self.context("missing"), self.context("quoted")], 200
        )
        data = [
            tuple(r)
            for r in self.db.execute("SELECT * FROM public_media_posts ORDER BY post")
        ]
        self.assertEqual(
            data,
            [("missing", 1, 0, 110), ("quoted", 0, 1, 110), ("unknown", None, 0, 110)],
        )

    def test_periods_inputs_and_receipt_ages(self):
        start, end = 2_000_000, 4_000_000
        now = start + 4 * 86400
        p, q = self.context("p", ["1"]), self.context("q")
        self.arrival("p", start - 300)
        self.arrival("q", start + 1)
        public_media.capture(self.db, [p, q], start + 10)
        self.db.executemany(
            "INSERT INTO public_attempts VALUES(?,?,?)",
            [(0, "p", 1), (start, "p", 1), (start, "q", 0), (start, "legacy", 1)],
        )
        self.db.executemany(
            "INSERT INTO submissions(mode,post,at,note_id,rating,stage) VALUES(?,?,?,?,?,?)",
            [
                ("public", "p", start, "1", "CRH", "confirmed"),
                ("public", "q", now - 10, "2", "NMR", "confirmed"),
                ("public", "legacy", start + 5, "3", None, "confirmed"),
                ("test", "other", start, "4", "CRH", "confirmed"),
                ("public", "queued", start, None, None, "ready"),
            ],
        )
        self.db.execute(
            "INSERT INTO official_quality VALUES('public','p',0,'NMR',?)", (73 * 3600,)
        )
        with self.log.open("w") as f:
            for pid, at, mode, count in (
                ("p", start - 10, "public", 0),
                ("p", start, "public", 0),
                ("p", start + 2, "public", 1),
                ("p", start + 3, "public", 1),
                ("q", start + 2, "test", 2),
                ("q", start + 3, "public", None),
                ("q", now + 1, "public", 1),
                ("legacy", start + 1, "public", 0),
            ):
                row = {
                    "event": "draft_attempt",
                    "post_id": pid,
                    "at": datetime.fromtimestamp(at, UTC).isoformat(),
                    "mode": mode,
                }
                if count is not None:
                    row["attached_images"] = count
                f.write(json.dumps(row) + "\n")
            row.update(
                post_id="q",
                at=datetime.fromtimestamp(start + 10, UTC)
                .replace(tzinfo=None)
                .isoformat(),
                attached_images=3,
            )
            f.write(json.dumps(row) + "\n")
            f.write('{"event":"draft_attempt","mode":"public"')
        data = public_media.summarize(self.db, self.log, start, end, now)
        before = data["before_scoring"]["with_original_media"]
        self.assertEqual(
            (
                before["arrivals"],
                before["attempted_without_image"],
                before["confirmed_submissions"],
            ),
            (1, 1, 0),
        )
        groups = data["scoring_window"]
        scored = groups["with_original_media"]
        self.assertEqual(
            (
                scored["arrivals"],
                scored["attempted"],
                scored["attempted_supplied_image"],
                scored["currently_crh"],
            ),
            (0, 1, 1, 1),
        )
        self.assertEqual(scored["crh_at_72h_among_mature"]["rate"], 0)
        no = groups["without_original_media"]
        self.assertEqual(
            (
                no["attempted_input_unrecorded"],
                no["awaiting_72h"],
                no["crh_at_72h_among_mature"]["rate"],
            ),
            (1, 1, None),
        )
        old = groups["unknown"]
        self.assertEqual(
            (
                old["drafted"],
                old["current_status_unknown"],
                old["crh_at_72h_among_mature"]["pending_or_unknown"],
            ),
            (1, 1, 1),
        )
