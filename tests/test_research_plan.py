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
import research_plan
import research_trait
import rsi
from data_models import Post, PostWithContext, ProposedMisleadingNote


class ResearchPlanTests(TestCase):
    def test_query_plan_restores_model_balances_first_failures_and_tracks_actual_sources(
        self,
    ):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        db = rsi.connect(folder / "db")
        self.addCleanup(db.close)
        compete.initialize(db)
        rsi.policy(db, "fixture")
        ids = [str(i) for i in range(8)]
        db.executemany(
            "INSERT INTO work VALUES('test/fixture',?,NULL)", [(p,) for p in ids]
        )
        events = []

        def attempt(pid, outcome, **extra):
            return dict(
                event="draft_attempt",
                post_id=pid,
                outcome=outcome,
                stage="initial",
                mode="test",
                **extra,
            )

        events += [
            attempt("7", "nonpositive"),
            {"event": "started", "model": "fixture"},
        ]
        events += [
            attempt(p, "DRAFT FAILED EVIDENCE CHECK" if int(p) < 2 else "nonpositive")
            for p in ids[:4]
        ]
        events += [
            attempt("4", "NO NOTE NEEDED"),
            attempt("4", "nonpositive"),
            attempt("5", "nonpositive", research_model="other"),
            attempt("6", "nonpositive"),
        ]
        db.execute(
            "INSERT INTO submissions(mode,post,stage) VALUES('test','6','confirmed')"
        )
        log, path = folder / "events", folder / "plan"
        log.write_text("".join(json.dumps(e) + "\n" for e in events))
        self.assertEqual(
            research_plan.query_plan(db, "fixture", log, path, 12, "seed")["chosen"], 4
        )
        name = research_plan.register(db, "fixture", path, log)
        reserved = research_trait.pending(db, "fixture", name)
        self.assertEqual(set(reserved), set(ids[:4]))
        for group in (ids[:2], ids[2:4]):
            self.assertEqual(
                {reserved[p][0] for p in group}, {"control", "record_terms"}
            )
        post = PostWithContext(
            post=Post(
                post_id="0",
                author_id="a",
                created_at=datetime.now(UTC),
                text="Claim",
                media=[],
            )
        )
        _, _, trial = research_trait.select(db, "fixture", [post], reserved, 1, name)
        self.assertEqual(
            rsi.ResearchStrategy.decode(
                research_plan.policy_for(trial, "record_terms", [])
            ).search_recipe,
            research_plan.RECORD_QUERY,
        )
        self.assertEqual(
            rsi.ResearchStrategy.decode(
                research_plan.policy_for(trial, "control", [])
            ).search_recipe,
            research_plan.CONTROL_QUERY,
        )
        note = ProposedMisleadingNote(
            post_id="0",
            note_text="A fact. https://example.org/item",
            misleading_tags=[],
        )
        research_plan.finish(
            db,
            "fixture",
            "0",
            compete.Draft(
                "nonpositive", note, research_urls=("https://example.org/item#detail",)
            ),
        )
        groups = research_trait.results(db, "fixture", name)["arms"]
        self.assertEqual(groups[reserved["0"][0]]["verified_drafts_citing_lead"], 1)
        self.assertEqual(
            db.execute("SELECT count(*) FROM submissions").fetchone()[0], 1
        )
        arm = reserved["0"][0]
        policy_id = sha256(research_plan.policy_for(trial, arm, []).encode()).hexdigest()[:12]
        db.execute("UPDATE research_trait_cases SET outcome='positive' WHERE post='0'")
        db.execute(
            """INSERT INTO submissions(mode,post,generation,arm,stage,note_id,draft_digest,receipt_digest)
               VALUES('test','0',?,?,'confirmed','123','abc','abc')""",
            (trial.generation, f"research_trait/{name}/{arm}"),
        )
        db.execute("INSERT INTO official_quality VALUES('test','0',1,NULL,0)")
        event = attempt("0", "positive", research_model="fixture", policy_id=policy_id,
                        verified=True, draft_hash="abc", preliminary_source_urls=0,
                        preliminary_queries={"planned": 1, "completed": 1})
        with log.open("a") as f:
            for entry in [
                {"event": "batch", "mode": "test", "generation": trial.generation, "phase": "research_trait", "model": "fixture"},
                event, dict(event, policy_id="different", preliminary_source_urls=2),
                {"event": "started", "model": "fixture"}, dict(event, preliminary_source_urls=2),
            ]:
                f.write(json.dumps(entry) + "\n")
        routes = research_plan.query_results(db, log)["fixture"][name][arm]["routes"]
        self.assertEqual(set(routes), {"queries_without_source"})
        self.assertEqual(routes["queries_without_source"]["exact_three_high"], 1)
        db.execute("UPDATE submissions SET receipt_digest='changed' WHERE post='0'")
        changed = research_plan.query_results(db, log)["fixture"][name][arm]["routes"]
        self.assertEqual(changed["queries_without_source"]["exact_three_high"], 0)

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
