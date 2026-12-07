import json
import sqlite3
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from replay_public_revisions import select, summarize
from replay_rewrites import compare_arms
from rsi_feedback import operational


class PublicRevisionTests(TestCase):
    def test_freeze_one_valid_original_per_post_before_comparing_outcomes(self):
        with sqlite3.connect(":memory:") as db:
            db.execute(
                "CREATE TABLE learning_examples(model,mode,post,draft,score,digest,positive)"
            )
            db.execute("CREATE TABLE submissions(mode,post)")
            db.execute("INSERT INTO submissions VALUES('public','published')")
            db.execute("INSERT INTO submissions VALUES('test','young')")
            for pid, draft, score in (
                ("young", "first", -1),
                ("young", "best", -0.2),
                ("older", "older", -0.1),
                ("published", "published", 0),
                ("excluded", "old trial", 0),
                ("corrupt", "bad", 0),
                ("future", "bad date", 0),
                ("positive", "unused", 1),
            ):
                digest = (
                    sha256(draft.encode()).hexdigest()
                    if pid != "corrupt"
                    else "mismatched"
                )
                db.execute(
                    "INSERT INTO learning_examples VALUES('m','public',?,?,?,?,?)",
                    (pid, draft, score, digest, int(score > 0)),
                )
            now = 1800000000
            posts = [
                SimpleNamespace(
                    post=SimpleNamespace(
                        post_id=p, created_at=datetime.fromtimestamp(now - age, UTC)
                    )
                )
                for p, age in (
                    ("young", 28799),
                    ("older", 28800),
                    ("published", 1000),
                    ("excluded", 1000),
                    ("corrupt", 1000),
                    ("future", -1),
                    ("positive", 1000),
                )
            ]
            counts, groups = select(db, "m", posts, now, 4, {"excluded"})
        self.assertEqual(counts, {"under_8h": 1, "at_least_8h": 1})
        self.assertEqual(groups["under_8h"][0][1:3], ("best", -0.2))
        self.assertEqual(groups["at_least_8h"][0][0].post.post_id, "older")

    def test_precheck_cached_across_arms_and_source_adoption_counted(self):
        note = lambda t: SimpleNamespace(note_text=t)
        original = note("Original https://example.org/a")
        new = note("Changed https://example.org/b")
        post = SimpleNamespace(post=SimpleNamespace(post_id="7"))
        result = SimpleNamespace(note=new, draft=None)
        with (
            patch("replay_rewrites.research_post_and_write_note", return_value=result),
            patch("replay_rewrites.evaluate", return_value=0.5) as evaluate,
        ):
            pair = compare_arms(post, original, -0.2, None, {"x": {}, "y": {}})
        evaluate.assert_called_once()
        self.assertTrue(pair["x"]["verified_with_new_url"])
        self.assertTrue(pair["y"]["drafted"])
        with (
            patch(
                "replay_rewrites.research_post_and_write_note",
                return_value=SimpleNamespace(note=original, draft=None),
            ),
            patch("replay_rewrites.evaluate") as score_call,
        ):
            same = compare_arms(
                post, original, -0.2, None, {"original": {}, "expand": {}}
            )
        score_call.assert_not_called()
        self.assertFalse(same["original"]["verified_with_new_url"])
        self.assertEqual(same["expand"]["outcome"], "nonpositive")
        pair = {"original": same["original"], "expand": pair["y"]}
        incomplete = {
            "original": dict(pair["original"], outcome="error"),
            "expand": pair["expand"],
        }
        group = summarize([pair, incomplete])
        self.assertEqual(
            (group["wins"], group["comparable"], group["errors"]), (1, 1, 1)
        )
        self.assertEqual(group["arms"]["expand"]["verified_with_new_url"], 2)

    def test_only_finished_replay_aggregates_reach_the_designer(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "replays"
            path.mkdir()
            log = path / "formal-revision-run.jsonl"
            log.write_text(
                json.dumps(
                    {
                        "event": "formal_revision_start",
                        "selected_posts": {"under_8h": ["post"]},
                    }
                )
                + "\n"
            )
            with patch("rsi_feedback.summarize", return_value={}):
                self.assertNotIn(
                    "formal_revision_source_comparisons",
                    operational(path.parent, "public"),
                )
            with log.open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "event": "formal_revision_result",
                            "at": "now",
                            "groups": {"under_8h": {"selected": 1}},
                            "private": "discard",
                        }
                    )
                    + "\n"
                )
            with patch("rsi_feedback.summarize", return_value={}):
                result = operational(path.parent, "public")[
                    "formal_revision_source_comparisons"
                ]
                self.assertEqual(
                    result, [{"at": "now", "groups": {"under_8h": {"selected": 1}}}]
                )
