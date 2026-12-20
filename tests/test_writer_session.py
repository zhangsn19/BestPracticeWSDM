"""Offline checks of the session boundary. Never make public submissions in tests."""

import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import ranked_once
import writer_session as ws
from cnapi import get_api_eligible_posts as feed
from data_models import Post, PostWithContext, ProposedMisleadingNote
from draft import Draft


class WriterSessionTests(TestCase):
    def setUp(self):
        self.log = Path(self.enterContext(TemporaryDirectory())) / "trace.jsonl"
        self.item = PostWithContext(
            post=Post(
                post_id="101",
                author_id="45",
                text="All buses run every day.",
                media=[],
                created_at=datetime.now(UTC),
            )
        )
        self.note = ProposedMisleadingNote(
            post_id="101",
            note_text="Line 5 runs on weekdays. https://example.org/bus",
            misleading_tags=["factual_error"],
        )
        self.draft = Draft("nonpositive", self.note, -0.1, True)
        self.digest = sha256(self.note.note_text.encode()).hexdigest()

    def test_competition_never_selects_a_pool(self):
        with patch.object(feed, "run_xurl", return_value={"data": []}) as api:
            with ws.activate():
                feed.get_public_page(100)
                self.assertNotIn("post_selection", api.call_args.args[0][1])
            with ws.activate(personal_language="all"):
                feed.get_public_page(100, "next")
                self.assertIn(
                    "post_selection=feed_lang%3Aall", api.call_args.args[0][1]
                )
                feed.get_eligible_page(100, test_mode=True)
                self.assertNotIn("post_selection", api.call_args.args[0][1])
            feed.get_public_page(100)
            self.assertNotIn("post_selection", api.call_args.args[0][1])
            self.assertIsNone(ws.current.get())

    def test_personal_sources_cannot_leak_into_contest(self):
        with self.assertRaises(ValueError), ws.activate(sources=self.log):
            pass
        with self.assertRaises(ValueError), ws.activate(personal_language="es&extra=1"):
            pass
        self.log.write_text(json.dumps({"101": ["https://example.org/fare"]}))
        with ws.activate(personal_language="es", sources=self.log) as session:
            self.assertEqual(session.sources["101"], ("https://example.org/fare",))
        with ws.activate() as session:
            self.assertFalse(session.sources)

    def test_personal_refresh_never_guesses_another_id(self):
        with (
            ws.activate(personal_language="ja"),
            patch.object(
                feed,
                "get_public_page",
                side_effect=[([], "token"), ([self.item], None), ([self.item], None)],
            ),
        ):
            self.assertEqual(feed.get_original_for_review("101"), self.item)
            self.assertIsNone(feed.get_original_for_review("102"))

    def test_technical_language_failure_never_authorizes_send(self):
        with patch.object(ws, "check_language", return_value=False) as check:
            self.assertFalse(ws.language_ok(self.item, self.draft, self.log))
            check.assert_called_once_with(self.item.post.text, self.note.note_text)
        with (
            patch.object(ws, "currency_risk", return_value=True),
            patch.object(ws, "check_language") as check,
        ):
            self.assertFalse(ws.language_ok(self.item, self.draft, self.log))
            check.assert_not_called()

    def test_recovery_requires_verified_unseen_text_and_preserves_score(self):
        with (
            patch.object(ws, "propose_from_sources", return_value=self.note),
            patch.object(ws, "evaluate", return_value=-0.1) as score,
        ):
            urls = ("https://example.org/bus",)
            with ws.activate():
                self.assertIsNone(
                    ws.direct(
                        self.item, self.log, urls, "model", {("101", self.digest)}
                    )
                )
                score.assert_not_called()
                result = ws.direct(self.item, self.log, urls, "model", set())
                self.assertEqual((result.score, result.outcome), (-0.1, "nonpositive"))
                self.assertIsNone(result.quota_review)
                self.assertEqual(
                    ranked_once.previews(self.log, {"101"})[0].note, self.note
                )
                self.assertIsNone(
                    ws.direct(
                        self.item,
                        self.log,
                        ("https://example.org/unrelated",),
                        "model",
                        set(),
                    )
                )
                score.assert_called_once()

    def test_receipt_requires_id_post_body_and_approval(self):
        row = {
            "note_id": "303",
            "post_id": "101",
            "verdict": "approved",
            "draft_matches": True,
            "digest": self.digest,
        }
        with ws.activate():
            ws.confirm([row], "303", self.note, self.log)
            for key, value in (
                ("post_id", "102"),
                ("note_id", "304"),
                ("draft_matches", False),
                ("digest", "wrong"),
                ("verdict", "retry"),
                ("verdict", "withhold"),
            ):
                with self.assertRaises(ws.AuditStop):
                    ws.confirm([{**row, key: value}], "303", self.note, self.log)
            with self.assertRaises(ws.AuditStop):
                ws.confirm([], "303", self.note, self.log)

    def test_unverified_lead_falls_back_to_normal_research(self):
        with (
            patch.object(ws, "direct", return_value=None) as attempt,
            patch("compete.assess", return_value=self.draft) as assess,
        ):
            result = ranked_once.research(
                assess,
                self.item,
                self.log,
                "policy",
                "model",
                True,
                prior_urls=("https://example.org/fare",),
                helper_blocks=set(),
            )
            attempt.assert_called_once()
            self.assertIs(result, self.draft)
            self.assertEqual(
                assess.call_args.kwargs["prior_urls"], ("https://example.org/fare",)
            )

    def test_direct_draft_is_only_a_contender(self):
        with (
            patch.object(ws, "direct", return_value=self.draft),
            patch("compete.assess") as assess,
        ):
            result = ranked_once.research(
                assess,
                self.item,
                self.log,
                "policy",
                "model",
                False,
                prior_urls=("https://example.org/bus",),
                helper_blocks=set(),
            )
            self.assertIs(result, self.draft)
            self.assertIsNone(result.quota_review)
            assess.assert_not_called()

    def test_report_rechecks_published_text_against_local_approval(self):
        import writer_report

        events = [
            {
                "event": "public_final_review",
                "post_id": "101",
                "draft_hash": self.digest,
                "verdict": "approved",
            },
            {
                "event": "submitted",
                "mode": "public",
                "post_id": "101",
                "note_id": "303",
            },
            {
                "event": "public_receipt_audit",
                "post_id": "101",
                "note_id": "303",
                "verdict": "approved",
                "digest": self.digest,
                "draft_matches": True,
            },
        ]
        live = {"id": "303", "info": {"post_id": "101", "text": self.note.note_text}}
        self.assertTrue(writer_report.compare(events, [live])[0]["matched"])
        live["info"]["text"] += "!"
        self.assertFalse(writer_report.compare(events, [live])[0]["matched"])
        self.assertFalse(writer_report.compare(events, [])[0]["matched"])
        live["info"].update(post_id="102", text=self.note.note_text)
        self.assertFalse(writer_report.compare(events, [live])[0]["matched"])

    def test_ranked_send_and_stop_when_receipt_is_missing(self):
        from types import SimpleNamespace

        import compete
        import public_quota
        import rsi

        db = rsi.connect(":memory:")
        self.addCleanup(db.close)
        compete.initialize(db)
        now = compete.START + 86400
        for key in (
            "public_multi_agent",
            "public_expand_review",
            "public_research_on_quota",
            "quota_driven_public",
        ):
            compete.save(db, key, True)
        compete.save(db, "public_session_limit", 2)
        items = [
            self.item.model_copy(
                update={
                    "post": self.item.post.model_copy(
                        update={
                            "post_id": pid,
                            "created_at": datetime.fromtimestamp(now - 600, UTC),
                        }
                    )
                }
            )
            for pid in ["101", "102"]
        ]
        self.enterContext(ws.activate())
        self.enterContext(patch("compete.time.time", return_value=now))
        self.enterContext(patch("compete.get_notes_written", return_value=[]))
        self.enterContext(patch("compete.receipt_audit.run", return_value=[]))
        self.enterContext(
            patch(
                "public_quota.quota",
                return_value={"can_write_notes": True, "remaining_quota": 2},
            )
        )
        self.enterContext(
            patch(
                "public_source_review.get_original_for_review",
                side_effect=lambda pid: next(p for p in items if p.post.post_id == pid),
            )
        )
        self.enterContext(patch.object(ws, "check_language", return_value=True))
        self.enterContext(
            patch(
                "ranked_once.previews",
                return_value=[
                    Draft(
                        "nonpositive",
                        self.note.model_copy(update={"post_id": p.post.post_id}),
                        -0.1,
                        True,
                    )
                    for p in items
                ],
            )
        )

        def checked(post, note, hosts, *, model, audit, final):
            audit.update(
                supported=True,
                all_citations_checked=True,
                relation="direct_evidence",
                claim_verdict="supported",
            )
            return "gateway_pages"

        def panel(post, note, audit, **kwargs):
            audit["agent_panel"] = {
                "decision": "approved",
                "draft_hash": self.digest,
                "judge": {"source_kind": "firsthand"},
            }
            return "approved"

        self.enterContext(patch.object(public_quota, "verify_positive", checked))
        self.enterContext(patch.object(ranked_once.agent_panel, "review", panel))
        # Queueing behind a slow receipt must not turn an aged approval into a send.
        real_check = ranked_once.check
        checked_ids = []

        def slow_check(item, *args):
            result = real_check(item, *args)
            pid = item.post.post_id
            aged = pid not in checked_ids
            checked_ids.append(pid)
            return (*result[:2], result[2] - (125 if aged else 0), result[3])

        self.enterContext(patch.object(ranked_once, "check", side_effect=slow_check))
        submit = self.enterContext(
            patch("compete.submit_note", return_value={"data": {"id": "303"}})
        )
        args = SimpleNamespace(
            log=self.log,
            model="fixture",
            public_quota_model=None,
            workers=2,
            public_scope_publisher=[],
        )
        with self.assertRaises(ws.AuditStop):
            ranked_once.run(
                db,
                args,
                items,
                None,
                compete.remember,
                compete.flush,
                now + 100,
                SimpleNamespace(serving_policy="", generation=1),
                2,
                96 * 3600,
            )
        submit.assert_called_once()
        self.assertEqual(checked_ids.count(submit.call_args.args[0].post_id), 2)
        self.assertEqual(compete._public_counts(db), (1, 0))
        rows = [json.loads(x) for x in self.log.read_text().splitlines()]
        approved = next(r for r in rows if r["event"] == "public_final_review")
        self.assertEqual(approved["original"]["post"], self.item.post.text)
