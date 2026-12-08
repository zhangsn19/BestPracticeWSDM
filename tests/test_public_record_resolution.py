import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import public_record_resolution as study


class RecordResolutionTests(TestCase):
    def setUp(self):
        self.case = {
            "post": "p",
            "at": 1000,
            "first_crh": False,
            "choices": [
                {"note": "n1", "text": "first text", "x": ["x"]},
                {"note": "n2", "text": "second text", "x": ["y"]},
            ],
        }
        self.records = {
            p: {"text": p + " text", "posted_utc": "1970-01-01T00:00:01Z"}
            for p in ("p", "x", "y")
        }

    def test_two_orders_hide_outcomes_and_future_evidence(self):
        def judge(inputs, model):
            self.assertEqual(set(inputs), {"post", "A", "B"})
            self.assertNotIn("first_crh", json.dumps(inputs))
            for side in ("A", "B"):
                self.assertNotIn("status", inputs[side])
            if "cited_x_posts" not in inputs["A"]:
                return "A"
            return "B" if inputs["B"]["note"] == "second text" else "A"

        with patch.object(study, "judge", side_effect=judge) as called:
            result = study.compare(self.case, self.records, "model")
            self.assertEqual(
                result,
                {
                    "coverage": "assessed",
                    "text": "order_disagreement",
                    "records": "second",
                },
            )
            self.assertEqual(called.call_count, 4)
            self.records["y"]["posted_utc"] = "1970-01-01T00:00:02Z"
            self.assertEqual(
                study.compare(self.case, self.records, "model"),
                {"coverage": "missing_cited_record"},
            )
            self.assertEqual(called.call_count, 4)
        self.assertEqual(study.aggregate([(self.case, result)])["paired"]["gains"], 1)

    def test_trace_cannot_change_inputs_and_missing_seven_day_drops_whole_pair(self):
        with TemporaryDirectory() as root:
            base = Path(root)
            archive = base / "2026/12/07/noteStatusHistory"
            archive.mkdir(parents=True)
            (archive / "noteStatusHistory-00000.zip").touch()
            plan = {
                "release": "2026-12-06",
                "cohorts": {"later": {"cases": [self.case]}},
                "records": self.records,
            }
            trace = base / "trace"
            decision = {
                "post": "p",
                "period": "later",
                "coverage": "assessed",
                "text": "first",
                "records": "second",
            }
            trace.write_text(
                json.dumps(study.trace_header(plan, "model"))
                + "\n"
                + json.dumps(decision)
                + "\n"
            )

            def note(nid, created):
                return {
                    "noteId": nid,
                    "createdAtMillis": str(created),
                    "currentStatus": "CRH",
                    "timestampMillisOfCurrentStatus": "900000000",
                    "firstNonNMRStatus": "CRH",
                    "timestampMillisOfFirstNonNMRStatus": "6000",
                    "timestampMillisOfMostRecentStatusChange": "6000",
                }

            a, b = note("n1", 1000), note("n2", 1500)
            with patch.object(study, "tables", return_value=[a, b]):
                report = study.followup(plan, trace, date(2026, 12, 7), base)["groups"][
                    "later"
                ]
                self.assertEqual(
                    (report["early_records"], report["early_text"]), (1, 0)
                )
                self.assertEqual(
                    (report["at_seven_days_records"], report["at_seven_days_text"]),
                    (1, 1),
                )
                b["timestampMillisOfMostRecentStatusChange"] = "850000000"
                self.assertEqual(
                    study.followup(plan, trace, date(2026, 12, 7), base)["groups"][
                        "later"
                    ]["known_at_all_three"],
                    0,
                )
                self.case["choices"][1]["text"] = "changed version"
                with self.assertRaises(ValueError):
                    study.followup(plan, trace, date(2026, 12, 7), base)
