import json
from dataclasses import replace
from pathlib import Path
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from unittest import TestCase

import compete
import public_post_priority as priority
import replay_priority_queries as replay
import rsi


class PriorityQueryTests(TestCase):
    def test_both_query_arms_preserve_the_same_writing_and_verification_policy(self):
        base = rsi.ResearchStrategy("Check official records", use_attached_media=True).encode()
        a, b = (
            rsi.ResearchStrategy.decode(p) for p in replay.policies_for(base).values()
        )
        self.assertNotEqual(a.search_recipe, b.search_recipe)
        self.assertEqual(a, replace(b, search_recipe=a.search_recipe))
        self.assertTrue(a.use_attached_media)

    def test_concrete_completed_gaps_and_recheck_eligibility(self):
        with TemporaryDirectory() as folder, ExitStack() as connections:
            path = Path(folder)
            db = rsi.connect(path / "team.db")
            connections.callback(db.close)
            compete.initialize(db)
            for post, level, outcome in (
                ("specific", 2, "NOT ENOUGH EVIDENCE"),
                ("discrepancy", 3, None),
                ("generic", 1, "NOT ENOUGH EVIDENCE"),
                ("evaluated", 3, "nonpositive"),
                ("sending", 2, "DRAFT FAILED EVIDENCE CHECK"),
            ):
                db.execute(
                    "INSERT INTO public_post_priority(post,model,rule,level,first_outcome) VALUES(?,'m',?,?,?)",
                    (post, priority.PRIORITY_RULE, level, outcome),
                )
                db.execute("INSERT INTO work VALUES('public/m',?,NULL)", (post,))
            db.execute("""INSERT INTO public_priority_trials(model,rule,arm,fifo,ranked,pick,at,generation,policy,outcome)
                VALUES('m','r','gap_reader','a','discrepancy','discrepancy',10,1,'','DRAFT FAILED EVIDENCE CHECK')""")
            db.execute(
                "INSERT INTO submissions(mode,post,stage) VALUES('public','sending','sending')"
            )
            self.assertEqual(
                set(replay.available_gaps(db, "m")), {"specific", "discrepancy"}
            )
            log = path / "trace"
            policies = dict.fromkeys(replay.ARMS, "v1")
            start = {
                "event": replay.STUDY + "_start",
                "model": "m",
                "policy_ids": policies,
                "generation": 1,
                "selected_posts": {"under_eight_hours": ["specific", "discrepancy"]},
            }

            def pair(pid, first):
                return {
                    "event": replay.STUDY + "_pair",
                    "post_id": pid,
                    "arms": {
                        replay.ARMS[0]: {"outcome": first},
                        replay.ARMS[1]: {"outcome": "NOT ENOUGH EVIDENCE"},
                    },
                }

            records = [
                start,
                pair("specific", "error"),
                pair("discrepancy", "positive"),
                {"event": replay.STUDY + "_result"},
            ]
            log.write_text("\n".join(map(json.dumps, records)))
            self.assertEqual(replay.incomplete(log, "m", policies, 1), {"specific"})
            with self.assertRaises(ValueError):
                replay.incomplete(log, "m", policies, 2)
            log.write_text("\n".join(map(json.dumps, [*records[:2], records[-1]])))
            with self.assertRaises(ValueError):
                replay.incomplete(log, "m", policies, 1)
