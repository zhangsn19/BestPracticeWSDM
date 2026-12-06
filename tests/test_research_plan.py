from argparse import Namespace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import compete
import quality
import research_plan
import research_trait
import rsi
from data_models import Post, PostWithContext, ProposedMisleadingNote


class ResearchPlanTests(TestCase):
    @patch("compete.get_notes_written", return_value=[])
    @patch("compete.get_eligible_page")
    @patch("compete.assess")
    @patch("compete.submit_note")
    def test_frozen_sources_are_served_by_assignment_and_receipts_stay_separate(
        self, submit, assess, feed, receipts
    ):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        db = rsi.connect(folder / "db")
        self.addCleanup(db.close)
        compete.initialize(db)
        model = "fixture"
        trial = rsi.policy(db, model)
        path = folder / "plan"
        ids = ("1", "2", "3", "4")
        inputs = {pid: ["https://example.org/" + pid] for pid in ids}
        research_plan.write(
            path,
            "sources_a",
            trial,
            inputs,
            "research",
            "candidate links",
            "seed",
            9,
            3,
        )
        db.executemany(
            "INSERT INTO work VALUES('test/fixture',?,NULL)", [(p,) for p in ids]
        )
        log = folder / "events"
        log.touch()
        name = research_plan.register(db, model, path, log)
        self.assertEqual(research_trait.pending(db, model), {})
        reserved = research_trait.pending(db, model, name)
        self.assertEqual(
            sorted(v[0] for v in reserved.values()),
            ["control", "control", "sources", "sources"],
        )
        reopened = rsi.connect(folder / "db")
        self.addCleanup(reopened.close)
        research_plan.register(reopened, model, path, log)
        posts = [
            PostWithContext(
                post=Post(
                    post_id=p,
                    author_id="12",
                    created_at=datetime.now(UTC),
                    text="Fixture",
                    media=[],
                )
            )
            for p in ids
        ]
        feed.return_value = posts, None

        def evaluate(post, log, hint, **kwargs):
            pid = post.post.post_id
            self.assertEqual(kwargs["mode"], "test")
            self.assertEqual(inputs[pid][0] in hint, reserved[pid][0] == "sources")
            note = ProposedMisleadingNote(
                post_id=pid,
                note_text="A sourced detail " + inputs[pid][0],
                misleading_tags=[],
            )
            return compete.Draft("positive", note, 0.4, True)

        assess.side_effect = evaluate
        submit.side_effect = lambda n, **kw: {"data": {"id": "10" + n.post_id}}
        args = Namespace(
            model=model,
            public_corpus=False,
            publish_when_admitted=False,
            log=log,
            posts=10,
            workers=4,
            research_plans=[name],
        )
        compete.batch(reopened, args)
        compete.batch(reopened, args)
        self.assertEqual(submit.call_count, 4)
        self.assertTrue(all(c.kwargs["test_mode"] for c in submit.call_args_list))
        grades = {
            "evaluation_outcome": [
                {"evaluator_type": k, "evaluator_score_bucket": "High"}
                for k in quality.REQUIRED
            ]
        }
        receipts.return_value = [
            {
                "id": "10" + p,
                "info": {"text": "A sourced detail " + inputs[p][0], "post_id": p},
                "test_result": grades,
            }
            for p in ids
        ]
        metrics = compete.sync(reopened, log, "test")
        for group in metrics["qualification_research_plans"][model][name][
            "arms"
        ].values():
            self.assertEqual(group["official_three_high"]["successful"], 2)
            self.assertEqual(group["verified_drafts_citing_lead"], 2)
        self.assertNotIn(model, metrics["research_trait_trial"])
