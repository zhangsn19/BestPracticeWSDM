import json
from argparse import Namespace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import compete
import quality
import replay_recheck
import rsi
from data_models import Post, PostWithContext, ProposedMisleadingNote
from replay_feedback_revisions import TRAITS


class ReplayRecheckTests(TestCase):
    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_eligible_page")
    @patch("compete.submit_note", return_value={"data": {"id": "125"}})
    @patch("compete.assess")
    def test_only_verified_completed_replay_positives_receive_one_fresh_test_assessment(
        self, assess, submit, feed, receipts
    ):
        with TemporaryDirectory() as folder, ExitStack() as connections:
            root = Path(folder)
            db = rsi.connect(root / "db")
            connections.callback(db.close)
            compete.initialize(db)
            trial = rsi.policy(db, "fixture")
            policy = rsi.ResearchStrategy(TRAITS["evidence_detail"]).encode()
            db.execute(
                "INSERT INTO research_trait_setup VALUES(?,?,?,?,?,?,?)",
                ("fixture", "evidence_detail", trial.generation, "", policy, 0, 0),
            )
            ids = ("1", "2", "3", "4", "5")
            db.executemany(
                "INSERT INTO work VALUES('test/fixture',?,NULL)", [(p,) for p in ids]
            )
            db.execute(
                "INSERT INTO submissions(mode,post,stage) VALUES('test','3','confirmed')"
            )
            past_notes = {p: "Earlier version " + p for p in ids}
            rows = []
            for pid in ids:
                rows.append(
                    {
                        "event": "draft_attempt",
                        "stage": "initial",
                        "mode": "test",
                        "research_model": "fixture",
                        "post_id": pid,
                        "draft_hash": sha256(past_notes[pid].encode()).hexdigest(),
                        "policy_id": sha256(policy.encode()).hexdigest()[:12],
                        "score": 0.5,
                        "outcome": "positive",
                        "verified": pid != "4",
                    }
                )
                rows.append(
                    {
                        "event": "detail_research_pair",
                        "post_id": pid,
                        "outcomes": {
                            "detail": "nonpositive" if pid == "5" else "positive",
                            "control": "nonpositive",
                        },
                    }
                )
            rows.append(
                {
                    "event": "design_replay_result",
                    "model": "fixture",
                    "parent_generation": trial.generation,
                    "candidate_policy": TRAITS["evidence_detail"],
                    "selected": len(ids),
                }
            )
            path = root / "replay"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            replay_recheck.register(db, "fixture", [path])
            replay_recheck.register(db, "fixture", [path])
            self.assertEqual(replay_recheck.results(db)["registered_posts"], 2)
            posts = [
                PostWithContext(
                    post=Post(
                        post_id=p,
                        author_id="a",
                        created_at=datetime.now(UTC),
                        text="Claim",
                        media=[],
                    )
                )
                for p in ids
            ]
            db.execute(
                "INSERT INTO quality_assignments(generation,mode,post,arm) VALUES(?,'test','2','incumbent')",
                (trial.generation,),
            )
            feed.return_value = posts, None
            note = ProposedMisleadingNote(
                post_id="1",
                note_text="New evidence https://example.org/e",
                misleading_tags=[],
            )
            assess.return_value = compete.Draft("positive", note, 0.3, True)
            args = Namespace(
                model="fixture",
                public_corpus=False,
                publish_when_admitted=False,
                log=root / "events",
                posts=10,
                workers=2,
                recover_test_replay_positives=True,
            )
            compete.batch(db, args)
            compete.batch(db, args)
            self.assertEqual(assess.call_count, 1)
            self.assertEqual(assess.call_args.args[2], policy)
            submit.assert_called_once_with(note, test_mode=True)
            receipts.return_value = [
                {
                    "id": "125",
                    "info": {"post_id": "1", "text": note.note_text},
                    "test_result": {
                        "evaluation_outcome": [
                            {"evaluator_type": k, "evaluator_score_bucket": "High"}
                            for k in quality.REQUIRED
                        ]
                    },
                }
            ]
            result = compete.sync(db, args.log, "test")["positive_replay_rechecks"]
            self.assertEqual(result["confirmed_same_text_as_replay"], 0)
            self.assertEqual(result["official_three_high"]["successful"], 1)
