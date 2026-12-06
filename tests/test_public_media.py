import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import compete
import public_media
import rsi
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
