import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from authored_links import formal_cases
from cnapi.get_api_eligible_posts import _parse_posts_eligible_response
from data_models import PostWithContext
from note_writer.reader_sources import suggested_posts
from note_writer.write_note import (
    _get_post_with_context_description_for_prompt,
    research_post_and_write_note,
)
from public_self_citations import summarize
from replay_self_links import compare, run, without_self_links
from rsi_feedback import operational


def context():
    target = {
        "id": "10",
        "author_id": "100",
        "created_at": "2026-12-07T00:00:00Z",
        "text": "Original statement",
    }
    response = {
        "data": [
            dict(
                target,
                referenced_tweets=[
                    {"type": "quoted", "id": "20"},
                    {"type": "replied_to", "id": "30"},
                ],
            )
        ],
        "includes": {"tweets": [dict(target, id="30", text="Parent text")]},
    }
    return _parse_posts_eligible_response(response)[0]


class ReferenceContextTests(TestCase):
    def test_resolved_authored_links_use_displayed_text_in_each_role(self):
        short = "https://t.co/A"
        base = {"id": "10", "author_id": "100", "created_at": "2026-12-07T00:00:00Z"}

        def entity(token, target, **extra):
            return {"url": token, "expanded_url": target, **extra}

        target = dict(
            base,
            text=short,
            entities={
                "urls": [
                    entity(short, "https://example.org/truncated"),
                    entity(short + "B", "https://example.org/old"),
                ]
            },
            note_tweet={
                "text": f"Full text {short}B. {short}BBB https://t.co/M",
                "entities": {
                    "urls": [
                        entity(
                            short + "B",
                            "https://example.org/old",
                            unwound_url="https://example.org/full",
                        ),
                        entity(
                            "https://t.co/M", "https://example.org/image", media_key="1"
                        ),
                    ]
                },
            },
            referenced_tweets=[{"type": "quoted", "id": "20"}],
        )
        ref = dict(
            base,
            id="20",
            text=short,
            entities={"urls": [entity(short, "https://example.org/ref")]},
        )
        raw = {"data": [target], "includes": {"tweets": [ref]}}
        with patch("cnapi.get_api_eligible_posts.run_xurl", return_value=raw) as fetch:
            page, cases = formal_cases()
        self.assertIn(",entities&", fetch.call_args.args[0][1])
        self.assertIn("test_mode=false", fetch.call_args.args[0][1])
        expanded, urls = cases["10"]
        self.assertEqual(urls, {"https://example.org/full", "https://example.org/ref"})
        self.assertEqual(
            expanded.post.text,
            f"Full text https://example.org/full. {short}BBB https://t.co/M",
        )
        self.assertEqual(expanded.quoted_post.text, "https://example.org/ref")
        self.assertEqual(page[0].post.text, target["note_tweet"]["text"])
        self.assertEqual(page[0].quoted_post.text, short)

    def test_authored_replay_counts_exact_verified_destination_and_skips_own_note(self):
        item = context()
        url = "https://example.org/record"
        changed = item.model_copy(
            update={"post": item.post.model_copy(update={"text": url})}
        )
        other = item.model_copy(
            update={"post": item.post.model_copy(update={"post_id": "11"})}
        )
        cases = {"10": (changed, {url}), "11": (other, {url})}
        with TemporaryDirectory() as tmp, sqlite3.connect(":memory:") as db:
            log = Path(tmp) / "replays/formal-authored-link-demo.jsonl"
            db.execute("CREATE TABLE submissions(mode,post)")
            db.execute("INSERT INTO submissions VALUES('public','11')")
            with (
                patch(
                    "replay_self_links.formal_cases",
                    return_value=([item, other], cases),
                ),
                patch(
                    "replay_self_links.time.time",
                    return_value=item.post.created_at.timestamp() + 3600,
                ),
                patch(
                    "replay_self_links.latest_trial",
                    return_value=SimpleNamespace(generation=2, serving_policy="policy"),
                ),
                patch("replay_self_links.assess") as assess,
                patch.dict("os.environ"),
            ):
                assess.side_effect = [
                    SimpleNamespace(
                        note=None, generated=True, outcome="DRAFT FAILED EVIDENCE CHECK"
                    ),
                    SimpleNamespace(
                        note=SimpleNamespace(note_text="See " + url + "#p"),
                        generated=True,
                        outcome="positive",
                    ),
                ]
                result = run(db, "fixture", log, 4, 1, [], expand_authored=True)
                repeat = run(
                    db,
                    "fixture",
                    Path(tmp) / "repeat",
                    4,
                    1,
                    [log],
                    expand_authored=True,
                )
                self.assertEqual(repeat["groups"]["under_8h"]["selected"], 0)
                second_log = Path(tmp) / "repeat-in-reverse"
                assess.side_effect = None
                assess.return_value = SimpleNamespace(
                    note=None, generated=False, outcome="NO NOTE NEEDED"
                )
                rerun = run(
                    db,
                    "fixture",
                    second_log,
                    1,
                    1,
                    [],
                    expand_authored=True,
                    repeat_cohort=log,
                )
                self.assertEqual(rerun["previously_selected_in_repeat"], 1)
                self.assertEqual(rerun["groups"]["under_8h"]["selected"], 1)
                self.assertEqual(
                    [call.args[0] for call in assess.call_args_list[-2:]],
                    [changed, item],
                )
                db.execute("INSERT INTO submissions VALUES('public','10')")
                missing = run(
                    db,
                    "fixture",
                    Path(tmp) / "gone",
                    1,
                    1,
                    [],
                    expand_authored=True,
                    repeat_cohort=log,
                )
                self.assertEqual(missing["previously_selected_in_repeat"], 1)
                self.assertEqual(missing["groups"]["under_8h"]["selected"], 0)
            arm = next(g for g in result["groups"].values() if g["selected"])
            self.assertEqual(
                (arm["selected"], arm["wins"], result["feed_posts"]), (1, 1, 2)
            )
            self.assertEqual(
                arm["arms"]["expanded_destinations"]["verified_citing_destination"], 1
            )
            self.assertEqual(arm["arms"]["as_received"]["verified"], 0)
            self.assertEqual(
                [c.args[:3] for c in assess.call_args_list[:2]],
                [(item, log, "policy"), (changed, log, "policy")],
            )
            with patch("rsi_feedback.summarize", return_value={}):
                feedback = operational(Path(tmp), "public")["authored_link_comparisons"]
            self.assertEqual(feedback[0]["groups"], result["groups"])
            self.assertNotIn(url, json.dumps(feedback))

    def test_available_and_unavailable_references_reach_research_and_verification(self):
        item = context()
        self.assertIsNone(item.quoted_post)
        self.assertEqual(item.in_reply_to_post.post_id, "30")
        self.assertEqual(
            [(r.relation, r.post_id) for r in item.unavailable_references],
            [("quoted", "20")],
        )
        desc = _get_post_with_context_description_for_prompt(item)
        self.assertIn("quoted post 20. X did not supply its contents.", desc)
        self.assertIn("Parent text", desc)
        self.assertEqual(
            PostWithContext.model_validate(
                {"post": item.post.model_dump()}
            ).unavailable_references,
            [],
        )
        with patch("note_writer.write_note.get_grok_search_json_response") as model:
            model.side_effect = [
                {
                    "decision": "WRITE NOTE",
                    "note_text": "An independently supported correction. https://example.org/record",
                    "misleading_tags": ["factual_error"],
                },
                {"supported": True},
            ]
            self.assertIsNotNone(research_post_and_write_note(item).note)
            self.assertEqual(model.call_count, 2)
            self.assertTrue(
                all(
                    "quoted post 20. X did not supply its contents." in call.args[0]
                    for call in model.call_args_list
                )
            )

    def test_filter_self_links_preserves_context_and_all_other_reader_leads(self):
        item = context()
        urls = [
            "https://twitter.com/i/web/status/10?x=1",
            "https://x.com/u/status/20",
            "https://x.com/i/status/30",
            "https://example.org/report",
            "https://x.com/u/status/10/photo/1",
        ]
        item.suggested_source_links_with_counts = [{"url": url} for url in urls]
        filtered = without_self_links(item)
        self.assertEqual(
            [e["url"] for e in item.suggested_source_links_with_counts], urls
        )
        self.assertEqual(
            [e["url"] for e in filtered.suggested_source_links_with_counts], urls[1:]
        )
        self.assertEqual(filtered.in_reply_to_post, item.in_reply_to_post)
        self.assertEqual(filtered.unavailable_references, item.unavailable_references)
        self.assertEqual(suggested_posts(item), [])
        self.assertIsNone(without_self_links(filtered))
        item.suggested_source_links_with_counts = [
            {"url": u} for u in [*urls[1:4], urls[0]]
        ]
        self.assertIsNone(without_self_links(item))

    def test_archive_splits_target_mixed_and_other_before_matching(self):
        def row(nid, pid, writer, at, urls, helpful):
            return SimpleNamespace(
                note=nid, post=pid, writer=writer, at=at, sources=urls, helpful=helpful
            )

        target = "https://x.com/u/status/10"
        other = "https://example.org/correction"
        rows = [
            row("1", "10", "A", 300, [target], True),
            row("2", "10", "B", 310, [other], None),
            row("3", "10", "B", 0, [other], True),
            row("4", "10", "C", 303, [target, other], False),
            row("5", "11", "D", 20, ["https://x.com/u/status/11"], False),
            row("6", "11", "E", 20, [other], True),
        ]
        result = summarize(rows)
        self.assertEqual(result["counts"]["only_target"]["eligible"], 2)
        self.assertEqual(result["counts"]["target_and_other"]["eligible"], 1)
        self.assertEqual(result["counts"]["other_only"]["with_status"], 2)
        paired = result["closest_same_post_within_hour"]
        self.assertEqual(
            (
                paired["selected"],
                paired["both_status_available"],
                paired["other_was_only_crh"],
            ),
            (2, 1, 1),
        )

    def test_scores_both_orders_and_accounts_for_failed_arm(self):
        item = context()
        cases = {"as_received": item, "omit_self_link": item}
        note = SimpleNamespace(note_text="Link https://x.com/u/status/10")
        with TemporaryDirectory() as tmp, patch("replay_self_links.assess") as assess:
            assess.side_effect = [
                RuntimeError(),
                SimpleNamespace(note=note, generated=True, outcome="nonpositive"),
            ]
            result = compare(cases, False, "frozen policy", Path(tmp) / "run")
            self.assertEqual(
                [c.kwargs["trace_stage"] for c in assess.call_args_list],
                ["self_link_replay/omit_self_link", "self_link_replay/as_received"],
            )
            self.assertEqual(result["omit_self_link"]["outcome"], "error")
            self.assertTrue(result["as_received"]["verified_citing_only_self"])

    def test_formal_entrypoint_reuses_policy_skips_submissions_and_excludes_previous_cohort(
        self,
    ):
        first = context()
        first.suggested_source_links_with_counts = [
            {"url": "https://x.com/u/status/10"}
        ]
        second = first.model_copy(
            update={
                "post": first.post.model_copy(update={"post_id": "11"}),
                "suggested_source_links_with_counts": [
                    {"url": "https://x.com/u/status/11"}
                ],
            }
        )
        with TemporaryDirectory() as root, sqlite3.connect(":memory:") as db:
            directory = Path(root)
            db.execute("CREATE TABLE submissions(mode,post)")
            db.execute("INSERT INTO submissions VALUES('public','11')")
            log = directory / "replays/formal-self-link-initial.jsonl"
            with (
                patch(
                    "replay_self_links.get_public_page",
                    return_value=([first, second], None),
                ),
                patch(
                    "replay_self_links.latest_trial",
                    return_value=SimpleNamespace(generation=1, serving_policy="frozen"),
                ),
                patch(
                    "replay_self_links.time.time",
                    return_value=first.post.created_at.timestamp() + 8 * 3600,
                ),
                patch(
                    "replay_self_links.assess",
                    return_value=SimpleNamespace(
                        note=None, generated=False, outcome="NO NOTE NEEDED"
                    ),
                ),
                patch.dict("os.environ"),
            ):
                result = run(db, "fixture", log, 8, 1, [])
                self.assertEqual(result["groups"]["at_least_8h"]["comparable"], 1)
                self.assertEqual(result["groups"]["under_8h"]["selected"], 0)
                self.assertEqual(
                    json.loads(log.read_text().splitlines()[0])["selected_posts"][
                        "at_least_8h"
                    ],
                    ["10"],
                )
                later = run(
                    db, "fixture", directory / "replays/another.jsonl", 8, 1, [log]
                )
                self.assertEqual(later["groups"]["at_least_8h"]["selected"], 0)
            with patch("rsi_feedback.summarize", return_value={}):
                seen = operational(directory, "public")["reader_self_link_comparisons"]
            self.assertEqual(seen[0]["groups"], result["groups"])
            self.assertNotIn("selected_posts", seen[0])
