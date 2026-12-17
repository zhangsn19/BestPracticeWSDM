import json
import sqlite3
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import compete
import replay_reader_queries as replay
import rsi
import rsi_feedback
from data_models import Post, PostWithContext, ProposedMisleadingNote


class ReaderQueryTests(TestCase):
    @patch("replay_reader_queries.assess")
    @patch("replay_reader_queries.get_public_page")
    def test_readonly_cohorts_fresh_searches_feedback_and_disjoint_replication(
        self, page, assess
    ):
        with TemporaryDirectory() as tmp, ExitStack() as connections:
            root = Path(tmp)
            path = root / "writer.db"
            db = rsi.connect(path)
            connections.callback(db.close)
            compete.initialize(db)
            trial = rsi.policy(db, "fixture", mode="public")
            now = time.time()
            posts = []
            for pid in (
                "first",
                "second",
                "unresolved",
                "submitted",
                "old",
                "unseen",
                "no_clues",
                "ignored",
                "new_candidate",
            ):
                created = now - (9 * 3600 if pid == "old" else 600)
                post = PostWithContext(
                    post=Post(
                        post_id=pid,
                        author_id="1",
                        text="Test post",
                        media=[],
                        created_at=datetime.fromtimestamp(created, UTC),
                    ),
                    note_request_suggestions=[]
                    if pid == "no_clues"
                    else [{"suggestion": "reader snippet"}],
                )
                if pid != "unseen":
                    posts.append(post)
                if pid in ("unresolved", "new_candidate"):
                    db.execute(
                        "INSERT INTO public_feed_impressions VALUES(?,?,?,10)",
                        (pid, now, created),
                    )
                if pid == "unresolved":
                    db.execute(
                        """INSERT INTO public_evidence_retry(post,generation,initial,arm,enrolled,outcome)
                       VALUES(?,?,'NOT ENOUGH EVIDENCE','repeat',?,'NOT ENOUGH EVIDENCE')""",
                        (pid, trial.generation, now),
                    )
                else:
                    db.execute("INSERT INTO work VALUES('public',?,NULL)", (pid,))
            db.execute(
                "INSERT INTO submissions(mode,post,stage) VALUES('public','submitted','ready')"
            )
            db.commit()
            ro = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
            connections.callback(ro.close)
            page.return_value = (posts, None)
            prior = root / "prior"
            prior.write_text(
                json.dumps(
                    {
                        "event": "reader_query_replay_start",
                        "selected_posts": {"baseline": ["ignored"]},
                    }
                )
            )

            def draft(item, log, policy, *, mode, trace_stage):
                strategy = rsi.ResearchStrategy.decode(policy)
                self.assertTrue(strategy.search_recipe)
                self.assertFalse(strategy.use_request_suggestions)
                self.assertEqual(
                    strategy.reader_query, trace_stage.endswith("/reader_clues")
                )
                if not strategy.reader_query:
                    return compete.Draft("NOT ENOUGH EVIDENCE")
                record = "https://example.org/primary"
                note = ProposedMisleadingNote(
                    post_id=item.post.post_id,
                    note_text="Statement " + record,
                    misleading_tags=["factual_error"],
                )
                return compete.Draft(
                    "positive", note, 0.1, True, research_urls=(record + "#page",)
                )

            assess.side_effect = draft
            log = root / "replays/reader-query-1.jsonl"
            data = replay.run(ro, "fixture", log, workers=1, exclude=[prior])
            self.assertEqual(
                {k: v["selected"] for k, v in data.items()},
                {"baseline": 2, "after_evidence_retry": 1},
            )
            self.assertEqual(
                data["baseline"]["arms"]["reader_clues"][
                    "verified_citing_returned_url"
                ],
                2,
            )
            self.assertEqual(data["after_evidence_retry"]["wins"], 1)
            summary = rsi_feedback.reader_query_replays(root)
            self.assertEqual(summary[0]["groups"], data)
            self.assertNotIn("snippet", json.dumps(summary))
            other = replay.run(
                ro, "fixture", root / "next", workers=1, exclude=[prior, log]
            )
            self.assertTrue(all(v["selected"] == 0 for v in other.values()))
            self.assertEqual(assess.call_count, 6)
            complete = list(replay.read_events(log))
            broken = root / "incomplete-pair.jsonl"
            for row in complete:
                if (
                    row.get("event") == "reader_query_replay_pair"
                    and row["post_id"] == "unresolved"
                ):
                    row["arms"]["reader_clues"]["outcome"] = "error"
            broken.write_text("".join(json.dumps(row) + "\n" for row in complete))
            repeated = replay.run(
                ro, "fixture", root / "repeated", workers=1, retry_incomplete=[broken]
            )
            self.assertEqual(repeated["baseline"]["selected"], 0)
            self.assertEqual(repeated["after_evidence_retry"]["comparable"], 1)
            self.assertEqual(assess.call_count, 8)
            complete[0]["policy_ids"] = {
                "post_only": "different",
                "reader_clues": "changed",
            }
            broken.write_text("".join(json.dumps(row) + "\n" for row in complete))
            with self.assertRaisesRegex(ValueError, "same query policies"):
                replay.run(
                    ro,
                    "fixture",
                    root / "invalid",
                    workers=1,
                    retry_incomplete=[broken],
                )
            legacy = rsi.ResearchStrategy("old").encode()
            self.assertNotIn("reader_query", legacy)
            self.assertTrue(
                rsi.ResearchStrategy.decode(
                    replace(
                        rsi.ResearchStrategy.decode(legacy), reader_query=True
                    ).encode()
                ).reader_query
            )
