import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import compete
from replay_priority_passages import (
    ARMS,
    compare,
    frozen_policy,
    previous_draft_links,
    source_material,
)
from retry_yield import read_events
from rsi import ResearchStrategy, connect


class PriorityPassageTests(TestCase):
    def test_leads_shared_and_only_treatment_has_passages(self):
        base = ResearchStrategy(
            "independently verify",
            use_attached_media=True,
            open_citations=True,
            reader_query=True,
            search_recipe="make a plan",
        ).encode()
        leads = [{"url": "https://example.org/one", "finding": "reported figure"}]
        pages = [
            {"url": leads[0]["url"], "passages": ["The published figure was revised."]}
        ]
        a, b = [
            ResearchStrategy.decode(frozen_policy(base, leads, records))
            for records in ([], pages)
        ]
        self.assertEqual(replace(a, instruction=b.instruction), b)
        self.assertTrue(a.use_attached_media and a.open_citations)
        self.assertFalse(a.search_recipe or a.reader_query)
        blobs = [json.loads(p.instruction.rsplit("\n", 1)[1]) for p in (a, b)]
        self.assertEqual([x["leads"] for x in blobs], [leads, leads])
        self.assertEqual([x["direct_excerpts"] for x in blobs], [[], pages])

    def test_unavailable_records_stay_in_selection_denominator(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            args = SimpleNamespace(
                plan=root / "plan",
                sources=root / "sources",
                log=root / "trace",
                workers=1,
                new_records_since=None,
            )
            row = {
                "group": "under_eight_hours",
                "context": {"post": {"post_id": "123"}},
                "leads": [{"url": "https://example.org/one", "finding": ""}],
                "lookup_error": None,
            }
            args.plan.write_text(
                json.dumps(
                    {
                        "model": "m",
                        "generation": 9,
                        "eligible": {"under_eight_hours": 3},
                        "rows": [row],
                        "policy": "check the date",
                    }
                )
            )
            source = {
                "plan_sha256": "different",
                "materials": {
                    "123": {
                        "states": {"https://example.org/one": "http_403"},
                        "records": [],
                    }
                },
            }
            args.sources.write_text(json.dumps(source))
            with self.assertRaises(ValueError):
                compare(args)
            self.assertFalse(args.log.exists())
            source["plan_sha256"] = sha256(args.plan.read_bytes()).hexdigest()
            args.sources.write_text(json.dumps(source))
            with (
                patch.dict("os.environ"),
                patch("replay_priority_passages.assess") as assess,
            ):
                compare(args)
            assess.assert_not_called()
            group = list(read_events(args.log))[-1]["groups"]["under_eight_hours"]
            self.assertEqual(
                [
                    group[k]
                    for k in (
                        "eligible",
                        "selected",
                        "with_leads",
                        "with_records",
                        "comparable",
                    )
                ],
                [3, 1, 1, 0, 0],
            )
            self.assertEqual(group["source_access"], {"http_403": 1})
            self.assertTrue(all(not group["arms"][a]["outcomes"] for a in ARMS))

    def test_retry_preserves_available_passages_and_closed_access_results(self):
        urls = ["https://example.org/" + s for s in ("fetched", "missing", "closed")]
        prior = {
            "states": dict(
                zip(urls, ["available", "request_error", "http_403"], strict=True)
            ),
            "records": [
                {
                    "url": urls[0],
                    "type": "publisher page",
                    "passages": ["Frozen record."],
                }
            ],
        }
        row = {
            "context": {"post": {"post_id": "1", "text": "record"}},
            "leads": [{"url": u, "finding": ""} for u in urls],
        }
        with patch(
            "replay_priority_passages.publisher_text",
            return_value=("available", ["Recovered record."]),
        ) as read:
            new = source_material(row, {"example.org"}, prior)
        read.assert_called_once_with(urls[1], {"example.org"})
        self.assertEqual(
            [r["passages"] for r in new["records"]],
            [["Frozen record."], ["Recovered record."]],
        )
        self.assertEqual(prior["states"][urls[1]], "request_error")

    def test_source_identification_and_blinded_draft_links(self):
        with TemporaryDirectory() as folder, ExitStack() as connections:
            db = connect(Path(folder) / "test.db")
            connections.callback(db.close)
            compete.initialize(db)
            for post, positive in (("1", 0), ("2", 1), ("3", 0)):
                db.execute(
                    """INSERT INTO learning_examples(model,mode,post,digest,draft,positive)
                    VALUES('m','public',?,'abc','Private text https://x.com/Wrong/status/9',?)""",
                    (post, positive),
                )
            db.execute(
                "INSERT INTO submissions(mode,post,stage) VALUES('public','3','sending')"
            )
            urls = previous_draft_links(db, "m")
            self.assertEqual(
                urls, {"1": [{"url": "https://x.com/Wrong/status/9", "finding": ""}]}
            )
            row = {
                "context": {"post": {"post_id": "1", "text": "claim"}},
                "leads": urls["1"],
            }
            with patch(
                "replay_priority_passages.official_x_records",
                return_value=[{"author": "correct"}],
            ):
                actual = source_material(row, set())
            self.assertEqual(actual["records"], [])
            self.assertEqual(
                actual["states"], {"https://x.com/Wrong/status/9": "author_mismatch"}
            )
