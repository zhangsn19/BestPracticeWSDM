import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from data_models import Post, PostWithContext
from draft import Draft
from replay_event_updates import forecast, run
from rsi import ResearchStrategy


class EligibleEventTests(TestCase):
    def test_blind_input_and_same_post_research_with_no_send(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan = root / "plan"
            tags = root / "tags"
            trace = root / "trace"
            rows = []
            for pid in ("123", "456"):
                ctx = PostWithContext(
                    post=Post(
                        post_id=pid,
                        author_id="1",
                        media=[],
                        text="An original.",
                        created_at=datetime.now(UTC),
                    ),
                    note_request_suggestions=[{"suggestion": "private clue"}],
                )
                rows.append(
                    {
                        "post": pid,
                        "group": "still_young",
                        "first": "NO NOTE NEEDED",
                        "context": ctx.model_dump(mode="json"),
                    }
                )
            plan.write_text(
                json.dumps(
                    {
                        "model": "test",
                        "at": 0,
                        "generation": 1,
                        "policy": "",
                        "population": {"still_young": 3},
                        "visible": {"still_young": 2},
                        "rows": rows,
                    }
                )
            )

            def predict(pid, orig, model):
                self.assertNotIn("private clue", str(orig))
                self.assertNotIn("NO NOTE NEEDED", str(orig))
                return (
                    {"decision": "check_now", "record": "Competition gamebook"}
                    if pid == "123"
                    else {"decision": "closed", "record": ""}
                )

            with patch("replay_event_updates.fixture", side_effect=predict):
                tags.write_text(json.dumps(forecast(plan, 2, True)))
            policies = []

            def assess(p, log, policy, **kwargs):
                self.assertEqual(p.post.post_id, "123")
                s = ResearchStrategy.decode(policy)
                self.assertTrue(s.open_citations and s.use_attached_media)
                policies.append(s.instruction)
                return Draft("NO NOTE NEEDED")

            with (
                patch("replay_event_updates.assess", side_effect=assess),
                patch("compete.submit_note") as send,
            ):
                report = run(plan, tags, trace, 2)
                send.assert_not_called()
            self.assertEqual(len(policies), 2)
            self.assertEqual(sum("Competition gamebook" in s for s in policies), 1)
            cell = report["groups"]["still_young"]
            self.assertEqual(
                (
                    cell["undrafted_posts"],
                    cell["visible"],
                    cell["classified"],
                    cell["comparable"],
                ),
                (3, 2, 2, 1),
            )
            wrong = json.loads(tags.read_bytes())
            wrong["plan_digest"] = sha256(b"other").hexdigest()
            tags.write_text(json.dumps(wrong))
            with self.assertRaises(ValueError):
                run(plan, tags, root / "other", 2)
