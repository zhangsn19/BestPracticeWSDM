import json
import sqlite3
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import compete
import public_early_replies as early


class EarlyReplyTests(TestCase):
    def test_archive_freeze_excludes_posts_with_any_earlier_note(self):
        at = int(datetime(2026, 12, 2, 5, tzinfo=UTC).timestamp()) * 1000
        rows = []
        for i in range(4):
            pid = str(((at - early.HOUR - 1288834974657) << 22) + i)
            rows.append(
                {
                    "tweetId": pid,
                    "noteId": str(20 + i),
                    "noteAuthorParticipantId": "writer",
                    "createdAtMillis": str(at + i * 1000),
                    "summary": "Context https://example.org/a",
                    "classification": "MISINFORMED_OR_POTENTIALLY_MISLEADING",
                }
            )
        rows.append(
            {
                **rows[0],
                "noteId": "1",
                "noteAuthorParticipantId": "other",
                "createdAtMillis": str(at - 1000),
                "summary": "",
            }
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            notes = root / "2026/12/08/notes"
            notes.mkdir(parents=True)
            (notes / "notes-00000.zip").touch()
            with (
                patch.object(early, "tables", return_value=rows),
                patch.object(early, "enrolled_writers", return_value={"writer"}),
            ):
                plan = early.archive_plan(root, date(2026, 12, 8), 32)
        self.assertEqual(plan["eligible"], {"earlier": 3})
        self.assertNotIn(rows[0]["tweetId"], {r["post"] for r in early.rows_in(plan)})

    def test_opposite_status_pairs_use_controls_once_and_allow_either_order(self):
        hour = early.HOUR
        rows = [
            {"post": p, "writer": "w", "at": i * hour, "created": (i - 1) * hour}
            for i, p in ((1, "n1"), (2, "h1"), (11, "h2"), (12, "n2"), (13, "missing"))
        ]
        labels = {"n1": "NMR", "h1": "CRH", "h2": "CRH", "n2": "NMR", "missing": None}
        result = early.opposite_pairs(rows, labels, 10)
        self.assertEqual(
            {tuple(r["post"] for r in pair) for pair in result},
            {("n1", "h1"), ("h2", "n2")},
        )

    def test_pairs_are_disjoint_and_same_writer_and_age(self):
        hour = early.HOUR

        def row(pid, writer, at, age):
            return {"post": pid, "writer": writer, "created": at - age, "at": at}

        rows = [
            row("old", "w", hour, hour),
            row("near", "w", 2 * hour, hour),
            row("different", "x", 2 * hour, hour),
            row("aged", "w", 3 * hour, 2 * hour),
            row("tomorrow", "w", 12 * hour, hour),
        ]
        pairs = early.paired(rows, 10)
        self.assertEqual([[a["post"], b["post"]] for a, b in pairs], [["old", "near"]])
        self.assertEqual(early.paired(list(reversed(rows)), 10), pairs)

    @patch("public_early_replies.run_xurl")
    def test_distinct_recent_authors_validate_target_time_and_coverage(self, lookup):
        created = 1_798_000_000_350
        end = (created + early.HOUR) // 1000

        def reply(i, author, offset):
            return {
                "id": str(i),
                "author_id": author,
                "created_at": datetime.fromtimestamp(end + offset, UTC).isoformat(),
                "referenced_tweets": [{"type": "replied_to", "id": "original"}],
            }

        data = [reply(1, "a", -550), reply(2, "a", -331), reply(3, "b", -1)]
        lookup.return_value = {"data": data, "meta": {"result_count": 3}}
        self.assertEqual(
            early.reply_breadth("original", created, end + 16)[
                "repliers_in_latest_ten"
            ],
            2,
        )
        data[0]["created_at"] = datetime.fromtimestamp(end, UTC).isoformat()
        self.assertEqual(
            early.reply_breadth("original", created, end + 16)["state"],
            "incomplete_response",
        )
        lookup.return_value = {"data": [], "meta": {"result_count": 0}}
        self.assertEqual(
            early.reply_breadth("original", created, end + 16)[
                "repliers_in_latest_ten"
            ],
            0,
        )
        self.assertEqual(
            early.reply_breadth("original", created, end + 7 * 86400)["state"],
            "outside_recent_search",
        )
        self.assertEqual(lookup.call_count, 3)

    def test_missing_signals_and_unknown_response_bounds(self):
        def row(pid, v):
            return {"post": pid, "impressions": v}

        pairs = [
            [row("a", 1), row("b", 2)],
            [row("c", 1), row("d", 2)],
            [row("e", 1), row("f", 2)],
        ]
        obs = {
            p: {"repliers_in_latest_ten": v}
            for p, v in {"a": 4, "b": 1, "c": 0, "e": 0, "f": 0}.items()
        }
        outcomes = {"b": False, "c": True, "d": False}
        cell = early.comparison(
            {"kind": "team", "pairs": {"team": pairs}}, obs, outcomes
        )["team"]
        self.assertEqual(
            (
                cell["changed_selection"],
                cell["missing_reply_measurement"],
                cell["signal_ties"],
            ),
            (1, 1, 1),
        )
        self.assertEqual(cell["change_bounds_over_all_slots"], [0, 2])
        self.assertEqual(cell["unresolved_switch"], 1)

    def test_trace_resume_preserves_complete_lines_and_checks_plan(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace"
            good = json.dumps({"plan": "a", "post": "m", "state": "observed"}).encode()
            path.write_bytes(good + b'\n{"plan":"a')
            self.assertEqual(set(early.trace_rows(path, "a", resume=True)), {"m"})
            self.assertEqual(path.read_bytes(), good + b"\n")
            with self.assertRaises(ValueError):
                early.trace_rows(path, "b")

    def test_team_maturity_and_exact_note_identity(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        compete.initialize(db)
        rows = [
            {"post": pid, "created": 0}
            for pid in ("n", "unsent", "sending", "rejected")
        ]
        db.executemany(
            """INSERT INTO submissions(mode,post,stage,note_id,draft_digest)
            VALUES('public',?,?,?,?)""",
            [
                ("n", "confirmed", "1", "right"),
                ("sending", "sending", None, None),
                ("rejected", "rejected", None, None),
            ],
        )
        db.execute(
            "INSERT INTO public_rating_receipts VALUES('1','n','other',72,'CRH',259200)"
        )
        outcomes, counts, stages = early.team_outcomes(db, rows, 100)
        self.assertEqual(outcomes, {})
        self.assertEqual(stages["confirmed"], {"n": True})
        self.assertEqual(counts["confirmed"], 1)
        db.execute(
            "INSERT INTO public_rating_receipts VALUES('1','n','right',72,'NMR',259201)"
        )
        self.assertEqual(
            early.team_outcomes(db, rows, 300000)[0],
            {"n": False, "unsent": False, "rejected": False},
        )

    def test_account_followup_reuses_frozen_choices_with_new_receipt(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        compete.initialize(db)
        db.executemany(
            "INSERT INTO public_feed_impressions VALUES(?,?,?,?)",
            [("a", 5500, 100, 5000), ("b", 5501, 101, 1000)],
        )
        db.execute(
            "INSERT INTO submissions(mode,post,stage,note_id,draft_digest) VALUES('public','b','confirmed','n','digest')"
        )
        plan = early.team_plan(db, 1)
        digest = sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertIsNone(early.tracked_team(db, folder, 300000))
            path = folder / "replays/early-reply-team-v1.json"
            path.parent.mkdir()
            path.write_text(json.dumps(plan))
            path.with_suffix(".jsonl").write_text(
                "".join(
                    json.dumps(
                        {
                            "plan": digest,
                            "post": pid,
                            "state": "observed",
                            "repliers_in_latest_ten": n,
                        }
                    )
                    + "\n"
                    for pid, n in [("a", 1), ("b", 9)]
                )
            )
            report = early.tracked_team(db, folder, 300000)
            self.assertEqual(
                report["crh_at_72h"]["before_scoring"]["unresolved_switch"], 1
            )
            db.execute(
                "INSERT INTO public_rating_receipts VALUES('n','b','digest',72,'CRH',259200)"
            )
            report = early.tracked_team(db, folder, 300001)
            self.assertEqual(
                report["crh_at_72h"]["before_scoring"]["only_reply_crh"], 1
            )
            db.execute("UPDATE public_feed_impressions SET impressions=0")
            self.assertEqual(
                early.tracked_team(db, folder, 300002)["state"], "unavailable"
            )
