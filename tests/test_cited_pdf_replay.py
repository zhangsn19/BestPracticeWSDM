import json
from argparse import Namespace
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import compete
import public_record_shadow as shadow
import replay_cited_pdfs as replay
import rsi
from note_writer.write_note import verification_prompt


class CitedPdfReplayTests(TestCase):
    def test_selection_keeps_page_fragment_and_local_evidence_together(self):
        pages = [
            "Unrelated index",
            "Four town libraries open in May.",
            "The remaining library opens in June.",
        ]
        self.assertEqual(
            replay.ranked_pages(pages, "four town libraries", "page=3", passages=True),
            [2, 1],
        )
        self.assertEqual(replay.ranked_pages(["", ""], "four town libraries", ""), [0])
        self.assertEqual(replay.ranked_pages([], "", "page=1"), [])
        self.assertEqual(
            replay.ranked_pages(
                ["無関係", "傷害致死と死体遺棄"], "傷害致死事件", "", passages=True
            ),
            [1],
        )

    def test_alter_exactly_one_number_and_preserve_every_citation(self):
        link = "https://docs.example/years.pdf#page=2"
        text = "At 4 years there was a change. " + link + " https://example.org/4-years"
        control = {"original": "4 years", "changed": "6 years", "url": link}
        self.assertEqual(
            replay.altered_quantity(text, control), text.replace("4 years", "6 years")
        )
        for original, changed in [
            ("4 years", "many years"),
            ("page=2", "page=3"),
            ("change", "range"),
        ]:
            with self.assertRaises(ValueError):
                replay.altered_quantity(
                    text, dict(control, original=original, changed=changed)
                )
        donor = "Other https://docs.example/other.pdf"
        self.assertEqual(
            replay.wrong_document(text, donor),
            text.replace(link, "https://docs.example/other.pdf"),
        )
        with self.assertRaises(ValueError):
            replay.wrong_document(text, text.replace("#page=2", "#page=3"))

    def test_pre_capture_rows_keep_unknown_coverage_until_seen_again(self):
        with TemporaryDirectory() as tmp, closing(rsi.connect(Path(tmp) / "db")) as db:
            path = Path(tmp) / "db"
            compete.initialize(db)
            db.execute("ALTER TABLE public_record_shadow DROP COLUMN pdf_count")
            shadow.initialize(db)
            draft = "Context. https://file.example/source.pdf"
            inputs = {"prompt": "model prompt", "images": []}
            shadow.enroll(
                path, "post", draft, "policy", "rewrite", "model", inputs, False, None
            )
            with db:
                db.execute("UPDATE public_record_shadow SET inputs=NULL,pdf_count=NULL")
            self.assertEqual(shadow.summary(db, 0)["pdf_capture"]["inputs_screened"], 0)
            shadow.enroll(
                path, "post", draft, "policy", "rewrite", "model", inputs, True, 0.8
            )
            found = db.execute(
                "SELECT inputs, state, original FROM public_record_shadow"
            ).fetchone()
            self.assertEqual(
                (json.loads(found[0])[0], found[1], found[2]),
                (draft, "no_external_x", 0),
            )
            self.assertIsNone(shadow.due(db))
            self.assertEqual(
                shadow.summary(db, 0)["pdf_capture"],
                {
                    "inputs_screened": 1,
                    "distinct_pdf_drafts": 1,
                    "ordinary_verifier_passed": 0,
                    "ordinary_verifier_rejected": 1,
                },
            )

    def test_prospective_rejected_input_keeps_post_media_and_only_updates_draft_for_control(
        self,
    ):
        url = "https://file.example/ruling.pdf#page=2"
        text = "The limit is 4 years. " + url
        changed = text.replace("4 years", "6 years")
        images = [["original post image", "https://pbs.twimg.com/media/fixture.jpg"]]
        prompt = verification_prompt(
            "Author repeats this verbatim: " + text, text, images
        )
        calls = []

        def judge(p, schema, *, images, model_override):
            calls.append((p, images))
            return {"supported": changed not in p}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "db"
            db = rsi.connect(path)
            compete.initialize(db)
            db.close()
            shadow.enroll(
                path,
                "post",
                text,
                "policy",
                "rewrite",
                "model",
                {"prompt": prompt, "images": images},
                False,
                None,
            )
            import hashlib

            digest = hashlib.sha256(text.encode()).hexdigest()
            ctl = root / "controls.json"
            ctl.write_text(
                json.dumps(
                    {
                        digest: {
                            "original": "4 years",
                            "changed": "6 years",
                            "source_page": 2,
                            "url": url,
                        }
                    }
                )
            )
            args = Namespace(
                db=path,
                cache=root / "cache",
                log=root / "run.jsonl",
                cohort="prospective",
                model="model",
                quantity_controls=ctl,
                page_selection="passage",
                workers=1,
                host=["file.example"],
            )
            doc = root / "fixture.pdf"
            doc.write_bytes(b"%PDF-fixture")
            with (
                patch.object(replay, "fetch_pdf", return_value=("available", doc)),
                patch.object(
                    replay,
                    "page_evidence",
                    return_value=(
                        [{"source": "physical page 2", "text": "4 years"}],
                        [["PDF page", "image"]],
                    ),
                ) as evidence,
                patch.object(
                    replay, "get_grok_search_json_response", side_effect=judge
                ),
            ):
                report = replay.run(args)
        self.assertTrue(all(c.args[0] == text for c in evidence.call_args_list))
        self.assertEqual(len(calls), 6)
        for p, media in calls:
            self.assertEqual(media[0], images[0])
            self.assertIn("Author repeats this verbatim: " + text, p)
        self.assertEqual(
            report["groups"]["original_rejections"]["altered_quantity"]["page_image"][
                "accepted"
            ],
            0,
        )
        self.assertEqual(report["groups"]["all"]["intact"]["page_text"]["accepted"], 1)
        self.assertEqual((report["prechecks_known"], report["exact_receipts"]), (0, 0))
