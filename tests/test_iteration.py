from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from iterate import run


class IterationTest(TestCase):
    @patch.dict("os.environ")
    @patch("iterate.run_xurl")
    @patch("iterate.research_post_and_write_note")
    @patch("iterate.get_eligible_page")
    def test_continues_until_x_returns_positive_score(self, feed, research, request):
        feed.return_value = ([
            SimpleNamespace(post=SimpleNamespace(post_id=post_id)) for post_id in ("1", "2")
        ], None)
        research.side_effect = lambda candidate, rejected=None, **options: SimpleNamespace(
            note=SimpleNamespace(post_id=candidate.post.post_id, note_text="Example draft")
        )

        def score(command):
            post_id = json.loads(command[-1])["post_id"]
            return {"data": {"claim_opinion_score": 0.7 if post_id == "2" else -0.2}}

        request.side_effect = score
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.jsonl"
            settings = Namespace(
                log=log, evaluate=True, models="fixture", rounds=1, posts=2, workers=1, pause=0
            )
            self.assertEqual(run(settings), 0)
            events = [json.loads(line) for line in log.read_text().splitlines()]
        reached = [event["post_id"] for event in events if event["event"] == "target_reached"]
        self.assertEqual(reached, ["2"])
        self.assertEqual(request.call_count, 2)

    @patch("iterate.submit_note")
    def test_submission_stays_in_test_mode_and_deduplicates(self, submit):
        from iterate import submit_qualification

        submit.return_value = {"data": {"id": "note1"}}
        candidate = SimpleNamespace(post_id="post1")
        submitted = set()
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.jsonl"
            submit_qualification(log, candidate, submitted)
            submit_qualification(log, candidate, submitted)
            events = [json.loads(line) for line in log.read_text().splitlines()]

        submit.assert_called_once_with(candidate, test_mode=True)
        self.assertEqual(events[-1]["note_id"], "note1")

    @patch("iterate.submit_note")
    @patch("iterate.get_posts_eligible_for_notes")
    def test_public_submission_waits_for_live_feed_access(self, feed, submit):
        from iterate import publish_when_admitted

        feed.side_effect = RuntimeError("X Community Notes API returned HTTP 403")
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.jsonl"
            self.assertFalse(publish_when_admitted(log, 3, set()))
        feed.assert_called_once_with(3, test_mode=False)
        submit.assert_not_called()
