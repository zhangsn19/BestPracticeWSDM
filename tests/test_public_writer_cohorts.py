import sqlite3
import unittest
from collections import Counter

import public_source_trial
from public_count_rate import note_yield
from public_reader_reach import calibration
from public_writer_cohorts import (
    DAY,
    first_day_status,
    matched_originals,
    split_cohort,
    volume_rate_choices,
)
from rsi import ResearchStrategy


class WriterCohortTests(unittest.TestCase):
    def test_first_transition_and_separate_discovery_window(self):
        cutoff = DAY * 10
        check = cutoff - DAY - DAY // 2
        notes = {
            str(at): {"id": str(at), "at": at, "team": False}
            for at in (
                check - DAY - 1,
                check - DAY,
                check - 1,
                check,
                cutoff - DAY,
                cutoff - DAY + 1,
            )
        }
        complete, train, test, _, _ = split_cohort(
            {"start": 0, "cutoff": cutoff, "notes": notes}
        )
        self.assertEqual(len(complete), 5)
        self.assertEqual([r["at"] for r in train], [check - DAY - 1])
        self.assertEqual([r["at"] for r in test], [check, cutoff - DAY])
        n = {"at": 0, "status": {"label": "NMR", "first": "CRH", "first_time": DAY}}
        self.assertEqual(first_day_status(n), "CRH")
        n["status"]["first_time"] += 1
        self.assertEqual(first_day_status(n), "no_transition")
        self.assertEqual(first_day_status({"at": 0, "status": None}), "unknown")

    def test_one_closest_pair_per_original_and_missing_status(self):
        group = [
            {"id": str(i), "pid": "p", "at": at, "status": status}
            for i, at, status in [
                (0, 12, None),
                (1, 23, None),
                (2, 11, None),
                (3, 22, None),
            ]
        ]
        tally = matched_originals(
            {"leaders": group[:2], "others": group[2:]},
            {n["id"]: Counter(HELPFUL=1) for n in group},
        )
        self.assertEqual(tally, {"posts": 1, "status_incomplete": 1, "votes_equal": 1})

    def test_late_reach_readings_and_missing_votes_are_excluded(self):
        with sqlite3.connect(":memory:") as db:
            db.executescript("""
                CREATE TABLE submissions(mode,stage,post,note_id,draft_digest,receipt_digest);
                CREATE TABLE public_feed_impressions(post,seen_at,created,impressions);
                CREATE TABLE public_reach_readings(post,landmark,observed,impressions);
                CREATE TABLE public_quota_reach_shadow(post,observed,selected,pool_size,growth_hour);
            """)
            epoch = 1288834974.657
            pid, nid = "4194304", str(3_600_000 << 22)
            db.execute(
                "INSERT INTO submissions VALUES('public','confirmed',?,?,'x','x')",
                (pid, nid),
            )
            db.execute(
                "INSERT INTO public_feed_impressions VALUES(?,?,?,50)",
                (pid, epoch + 60, epoch + 0.001),
            )
            db.execute(
                "INSERT INTO public_reach_readings VALUES(?,'late',?,99999)",
                (pid, epoch + 3601),
            )
            db.execute(
                "INSERT INTO public_quota_reach_shadow VALUES(?,?,1,1,999)",
                (pid, epoch + 3601),
            )
            result = calibration(db, {nid: 0})
            group = result["groups"]["all"]
            self.assertEqual((group["notes"], group["zero"]), (1, 1))
            self.assertEqual(group["signals"]["measured_growth_per_hour"]["notes"], 0)
            self.assertEqual(
                group["signals"]["growth_at_first_quota_offer"]["notes"], 0
            )
            self.assertEqual(calibration(db, {})["groups"]["all"]["notes"], 0)

    def test_trial_assignment_is_stable_and_only_exact_formal_receipts_count(self):
        with sqlite3.connect(":memory:") as db:
            public_source_trial.initialize(db)
            db.executescript("""CREATE TABLE submissions(mode,post,stage,arm,policy_id,draft_digest,
                receipt_digest,note_id); CREATE TABLE public_rating_receipts(post,note_id,digest,
                age_hours,rating,observed_age);""")
            base = ResearchStrategy("test")
            assigned = {}
            for i in range(48):
                pid = str(i)
                pair = public_source_trial.assign(db, pid, base, 1, "m")
                self.assertEqual(
                    pair, public_source_trial.assign(db, pid, base, 2, "m")
                )
                self.assertIsNone(
                    public_source_trial.assign(
                        db,
                        pid,
                        ResearchStrategy("test", search_recipe="existing"),
                        2,
                        "m",
                    )[1]
                )
                if pair[1]:
                    assigned[pid] = pair[1]
            arm_sizes = db.execute(
                "SELECT count(*),min(at) FROM public_quota_source_trials GROUP BY arm"
            ).fetchall()
            self.assertEqual(len(arm_sizes), 2)
            self.assertTrue(all(at == 1 for _, at in arm_sizes))
            self.assertLess(len(assigned), 48)
            pid, key = next(iter(assigned.items()))
            public_source_trial.finish(db, key, True, "draft")
            db.execute(
                "INSERT INTO submissions VALUES('public',?,'confirmed','public_quota_research',?,'draft','other','123')",
                (pid, key[1]),
            )
            self.assertFalse(
                any(
                    r.get("exact_confirmed")
                    for r in public_source_trial.feedback(db, {"123": 0}, 2e9)
                )
            )
            db.execute("UPDATE submissions SET receipt_digest='draft'")
            db.execute(
                "INSERT INTO public_rating_receipts VALUES(?,'123','draft',72,'CRH',?)",
                (pid, 84 * 3600),
            )
            (row,) = [
                r
                for r in public_source_trial.feedback(db, {"123": 0}, 2e9)
                if r.get("exact_confirmed")
            ]
            self.assertEqual((row["day_zero"], row["at_72h_missing"]), (1, 1))
            joint = row["mature_crh_yield"]
            self.assertEqual(
                joint["per_submitted_note"], {"count": 0, "denominator": 1, "rate": 0}
            )
            self.assertIsNone(joint["per_known_submission"]["rate"])
            self.assertEqual(
                joint["per_research_assignment"]["denominator"], row["assigned"]
            )
            db.execute("UPDATE public_rating_receipts SET observed_age=?", (75 * 3600,))
            (row,) = [
                r
                for r in public_source_trial.feedback(db, {}, 2e9)
                if r.get("exact_confirmed")
            ]
            self.assertEqual(row["mature_crh_yield"]["per_submitted_note"]["count"], 1)
            self.assertEqual(
                row["mature_crh_yield"]["per_research_assignment"]["count"], 1
            )
            db.execute("UPDATE public_quota_source_trials SET at=?", (2e9 - 80 * 3600,))
            (row,) = [
                r
                for r in public_source_trial.feedback(db, {}, 2e9)
                if r.get("exact_confirmed")
            ]
            self.assertIsNone(
                row["mature_crh_yield"]["per_research_assignment"]["rate"]
            )

    def test_high_volume_and_high_yield_tradeoffs_include_exact_ties(self):
        groups = {
            k: note_yield(
                ["CRH"] * h
                + ["unknown"] * missing
                + ["no_transition"] * (n - h - missing)
            )
            for k, h, n, missing in [
                ("volume", 12, 120, 10),
                ("balanced", 9, 60, 2),
                ("efficiency", 5, 20, 1),
                ("identical", 5, 20, 0),
                ("dominated", 4, 40, 0),
                ("empty", 0, 0, 0),
            ]
        }
        result = volume_rate_choices(groups)
        self.assertEqual(result["highest_count"], ["volume"])
        self.assertEqual(result["highest_rate"], ["efficiency", "identical"])
        self.assertEqual(
            result["count_and_rate_frontier"],
            ["balanced", "efficiency", "identical", "volume"],
        )
        self.assertEqual(groups["volume"]["crh_per_known_status"]["denominator"], 110)
        self.assertIsNone(groups["empty"]["crh_per_published"]["rate"])
        self.assertEqual(volume_rate_choices({"empty": groups["empty"]}), {})
