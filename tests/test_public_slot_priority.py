from hashlib import sha256
from types import SimpleNamespace
from unittest import TestCase

import compete
import public_slot_priority as study
import rsi
import validate_slot_priority
from public_priority_types import TYPES


class SlotPriorityTests(TestCase):
    def test_two_sources_of_evidence_can_reverse_the_reader_only_choice(self):
        training = {str(i): i < 15 for i in range(40)} | {"pending": None}
        tags = {p: "event" if p.isdigit() and int(p) < 20 else "rule" for p in training}
        quality = dict.fromkeys(TYPES, 0.10) | {"rule": 0.15}
        prior, scores = study.fit(training, tags, quality)
        self.assertEqual(prior["resolved"], 40)
        self.assertEqual(scores["rule"]["training"]["pending_or_unknown"], 1)
        self.assertGreater(scores["event"]["slot_score"], scores["rule"]["slot_score"])
        rows = [
            {
                "post": "a",
                "seen_at": 10,
                "created": 0,
                "drafted": 1,
                "stage": "confirmed",
                "submitted": 25,
                "rating": None,
            },
            {
                "post": "b",
                "seen_at": 11,
                "created": 0,
                "drafted": 0,
                "stage": None,
                "submitted": None,
                "rating": None,
            },
        ]
        tags = {"a": "event", "b": "rule"}
        early = study.evaluate(rows, tags, scores, prior["rate"], 28, 1e12)
        self.assertEqual(early["selections"]["two_stage"]["awaiting_maturity"], 1)
        self.assertIsNone(
            early["selections"]["two_stage"]["crh_per_mature_slot_bounds"]
        )
        late = study.evaluate(rows, tags, scores, prior["rate"], 93 * 3600, 1e12)
        self.assertEqual(
            late["selections"]["two_stage"]["crh_per_mature_slot_bounds"], [0, 1]
        )
        self.assertEqual(
            late["selections"]["reader_only"]["crh_per_mature_slot_bounds"], [0, 0]
        )
        self.assertEqual(late["closed_submission_pairs"]["reader_only"]["losses"], 1)

    def test_archive_common_labels_and_bounds_include_only_real_switches(self):
        labels = (True, None, False, True, None, None, False)
        rows = [SimpleNamespace(post=str(i), helpful=v) for i, v in enumerate(labels)]
        tags = {str(i): ("rule" if i % 2 else "event") for i in (0, 1, 2, 3, 4, 6)}
        scores = {
            "event": {"external_crh_score": 0.4, "slot_score": 0.1},
            "rule": {"external_crh_score": 0.2, "slot_score": 0.3},
        }
        report = validate_slot_priority.compare(rows, tags, scores)
        self.assertEqual(report["coverage"]["unpaired"], 1)
        self.assertEqual(
            report["same_known_pairs"],
            {"pairs": 1, "fifo_crh": 0, "reader_crh": 0, "two_stage_crh": 1},
        )
        diff = report["all_pair_differences"]["two_stage_vs_reader"]
        self.assertEqual((diff["net_lower"], diff["net_upper"]), (0, 1))
        self.assertEqual((diff["switched"], diff["known_switches"]), (2, 1))

    def test_prospective_uses_only_available_forecasts_on_new_disjoint_arrivals(self):
        from pathlib import Path
        from contextlib import ExitStack
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp, ExitStack() as connections:
            db = rsi.connect(Path(tmp) / "competition.sqlite3")
            compete.initialize(db)
            connections.callback(db.close)
            # Fit started at 10. Pair c/d is decided too late, e/f has an earlier submission,
            # g/h is a valid switch. A qualification overlap and an older fit are held out.
            for p, seen, tag, judged, fit in [
                ("a", 9, "rule", 11, "current"),
                ("b", 10, "rule", 12, "current"),
                ("c", 11, "rule", 13, "current"),
                ("d", 12, "event", 9 * 3600, "current"),
                ("e", 13, "rule", 14, "current"),
                ("f", 14, "event", 19, "current"),
                ("g", 15, "rule", 16, "current"),
                ("h", 16, "event", 18, "current"),
                ("i", 17, "rule", 18, "legacy"),
                ("j", 101, "event", 102, "current"),
            ]:
                db.execute(
                    "INSERT INTO public_feed_impressions VALUES(?,?,?,0)", (p, seen, 0)
                )
                db.execute(
                    """INSERT INTO public_type_shadow(post,fit,model,weights,status,tag,judged)
                    VALUES(?,?,'m','{}','scored',?,?)""",
                    (p, fit, tag, judged),
                )
            db.execute(
                "INSERT INTO submissions(mode,post,stage,at) VALUES('public','e','confirmed',18)"
            )
            db.execute("INSERT INTO public_attempts VALUES(0,'h',1)")
            db.execute(
                "INSERT INTO submissions(mode,post,stage,at) VALUES('public','h','confirmed',35)"
            )
            db.execute(
                "INSERT INTO official_quality VALUES('public','h',1,'CRH',?)",
                (72 * 3600,),
            )
            scores = {
                tag: {"external_crh_score": n, "slot_score": n, "submission_score": n}
                for tag, n in (("event", 0.4), ("rule", 0.1))
            }
            plan = {
                "frozen_at": 10,
                "reader_fit": "current",
                "model": "m",
                "scores": scores,
                "prior": 0.2,
                "training_post_hashes": [sha256(b"b").hexdigest()],
            }
            report = study.prospective(db, plan, 100, 1e12, 94 * 3600)
        period = report["periods"]["before_scoring"]
        self.assertEqual(
            report["excluded_qualification_overlaps"], {"before_scoring": 1}
        )
        self.assertEqual(period["coverage"]["late_forecasts"], 1)
        self.assertEqual(period["coverage"]["earlier_submission_or_unknown_time"], 1)
        self.assertEqual(period["coverage"]["pairs"], 3)
        self.assertEqual(report["periods"]["scoring_window"]["coverage"]["unpaired"], 1)
        chosen = period["selections"]["two_stage"]
        self.assertEqual(chosen["switched"], 1)
        self.assertEqual(chosen["mature_crh"], 1)
        self.assertEqual(chosen["crh_per_mature_confirmed_note_bounds"], [0.5, 1])
