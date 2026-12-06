import json
from argparse import Namespace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import compete
import quality
import research_trait
import rsi
from data_models import Post, PostWithContext, ProposedMisleadingNote
from replay_feedback_revisions import TRAITS


class ResearchTrialTests(TestCase):
    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_eligible_page")
    @patch("compete.assess")
    @patch("compete.submit_note")
    def test_disjoint_frozen_assignment_runs_through_normal_test_submission(
        self, submit, assess, page, receipts
    ):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        model = "fixture"
        db = rsi.connect(folder / "db")
        self.addCleanup(db.close)
        compete.initialize(db)
        gen = rsi.policy(db, model).generation
        prior = sha256(b"previous").hexdigest()
        ids = [str(i) for i in range(10)]
        db.executemany(
            "INSERT INTO work VALUES('test/fixture',?,NULL)", [(pid,) for pid in ids]
        )
        history = folder / "log"
        history.write_text(
            "".join(
                json.dumps(
                    {
                        "event": "draft_attempt",
                        "post_id": p,
                        "mode": "test",
                        "verified": True,
                        "draft_hash": prior,
                        "score": -1,
                        "at": "2026-12-01T00:00:00Z",
                    }
                )
                + "\n"
                for p in ids
            )
        )
        paths = []
        for p in ids[:2]:
            path = folder / ("replay" + p)
            rows = [
                {"event": "draft_attempt", "research_model": model},
                {"event": "detail_research_pair", "post_id": p},
                {
                    "event": "design_replay_result",
                    "parent_generation": gen,
                    "candidate_policy": TRAITS["evidence_detail"],
                    "selected": 1,
                    "model": model,
                },
            ]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            paths.append(path)
        db.execute(
            "INSERT INTO quality_assignments(generation,mode,post,arm) VALUES(?,'test','2','incumbent')",
            (gen,),
        )
        with self.assertRaises(ValueError):
            research_trait.freeze(db, model, paths[:1] * 2, history)
        research_trait.freeze(db, model, paths, history)
        pending = research_trait.pending(db, model)
        self.assertEqual(set(pending), set(ids[3:]))
        self.assertEqual(
            sorted(
                sum(v[0] == a for v in pending.values()) for a in ("control", "detail")
            ),
            [3, 4],
        )
        db.commit()
        reopened = rsi.connect(folder / "db")
        self.addCleanup(reopened.close)
        research_trait.freeze(reopened, model, [], folder / "absent")
        self.assertEqual(pending, research_trait.pending(reopened, model))
        posts = [
            PostWithContext(
                post=Post(
                    post_id=p,
                    author_id="12",
                    text="Example",
                    created_at=datetime.now(UTC),
                    media=[],
                )
            )
            for p in ids
        ]
        page.return_value = (posts, None)
        args = Namespace(
            model=model,
            public_corpus=False,
            publish_when_admitted=False,
            log=history,
            posts=12,
            workers=8,
            test_trait_replays=paths,
        )

        def draft(post, log, hint, **kwargs):
            self.assertEqual(kwargs["mode"], "test")
            self.assertEqual(kwargs["previously_scored_hashes"], [prior])
            pid = post.post.post_id
            if pending[pid][0] == "control":
                self.assertEqual(hint, "")
                return compete.Draft("NO NOTE NEEDED")
            self.assertEqual(
                rsi.ResearchStrategy.decode(hint).instruction, TRAITS["evidence_detail"]
            )
            note = ProposedMisleadingNote(
                post_id=pid,
                note_text="New sourced fact https://example.org",
                misleading_tags=[],
            )
            return compete.Draft("positive", note, 0.4, True)

        assess.side_effect = draft
        submit.side_effect = lambda note, **kw: {
            "data": {"id": str(100 + int(note.post_id))}
        }
        compete.batch(reopened, args)
        compete.batch(reopened, args)
        self.assertEqual(assess.call_count, len(pending))
        detailed = [p for p, v in pending.items() if v[0] == "detail"]
        self.assertEqual(submit.call_count, len(detailed))
        self.assertTrue(all(c.kwargs["test_mode"] for c in submit.call_args_list))
        grades = {
            "evaluation_outcome": [
                {"evaluator_type": k, "evaluator_score_bucket": "High"}
                for k in quality.REQUIRED
            ]
        }
        receipts.return_value = [
            {
                "id": str(100 + int(p)),
                "info": {"post_id": p, "text": "New sourced fact https://example.org"},
                "test_result": grades,
            }
            for p in detailed
        ]
        summary = compete.sync(reopened, history, "test")["research_trait_trial"][model]
        self.assertEqual(
            summary["arms"]["detail"]["official_three_high"]["successful"],
            len(detailed),
        )
        self.assertEqual(research_trait.pending(reopened, model), {})
