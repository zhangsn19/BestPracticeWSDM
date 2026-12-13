import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from cnapi.legacy_auth import request
from diagnose_reader_media import inspect_post
from public_length_pairs import Observation
from validate_reader_media import check, original_media, parent_cases
from validate_reader_verifier import ARMS, summarize


class ReaderMediaTests(TestCase):
    def test_flagged_source_has_no_model_attachment(self):
        page = {"data": [{"id": "1", "possibly_sensitive": True, "attachments": {"media_keys": ["v"]}}],
                "includes": {"media": [{"media_key": "v", "type": "photo", "url": "https://pbs.twimg.com/photo"}]}}
        with patch.dict("os.environ", NOTE_WRITER_SKIP_SENSITIVE="1"):
            self.assertEqual(original_media({"1"}, [page]), {"1": ("possibly_sensitive", ())})

    def test_exact_attachment_join_uses_posters_and_public_photo_urls(self):
        lookup = {
            "data": [
                {"id": "1", "attachments": {"media_keys": ["v", "other", "missing"]}},
                {"id": "2"},
                {"id": "3", "withheld": {"country_codes": ["X"]}},
            ],
            "includes": {
                "media": [
                    {
                        "media_key": "v",
                        "type": "video",
                        "url": "https://video.twimg.com/clip",
                        "preview_image_url": "https://pbs.twimg.com/poster",
                    },
                    {
                        "media_key": "other",
                        "type": "photo",
                        "url": "https://example.org/image",
                    },
                    {
                        "media_key": "unused",
                        "type": "photo",
                        "url": "https://pbs.twimg.com/extra",
                    },
                ]
            },
        }
        result = original_media({"1", "2", "3", "4"}, [lookup])
        state, ((label, url),) = result["1"]
        self.assertEqual(state, "partial")
        self.assertIn("preview frame only", label)
        self.assertEqual(url, "https://pbs.twimg.com/poster")
        self.assertEqual(
            [result[k][0] for k in "234"],
            ["no_attachment", "withheld", "post_unavailable"],
        )
        with self.assertRaises(ValueError):
            original_media({"1", "2", "3"}, [lookup, lookup])

    def test_legacy_lookup_allows_only_the_read_method(self):
        with self.assertRaises(ValueError):
            request(["-X", "POST", "/2/tweets?ids=1", "-d", "{}"])

    @patch("validate_reader_verifier._verify_note")
    @patch(
        "validate_reader_media.fetch_excerpt", return_value={"excerpt": "original post"}
    )
    def test_six_blinded_calls_only_treatment_receives_pixels(self, fetch, verify):
        pair = (
            Observation("10", "1", "a", 1, 10, (), True, "First text"),
            Observation("11", "1", "b", 2, 10, (), False, "Second text"),
        )
        images = (
            ("Original post attachment (photo).", "https://pbs.twimg.com/attached"),
        )
        verify.side_effect = lambda context, text, images: (
            bool(images) and text == "First text"
        )
        row = check(pair, {"1": ("available", images)})
        self.assertEqual(
            row["verdicts"]["first_crh"],
            {"standard": False, "repeat_standard": False, "original_media": True},
        )
        self.assertEqual(row["media_kind"], "photos")
        self.assertEqual(
            sum(c.kwargs["images"] == images for c in verify.call_args_list), 2
        )
        self.assertEqual(len({c.args[0] for c in verify.call_args_list}), 1)
        self.assertEqual(
            check(pair, {"1": ("no_attachment", ())})["context"], "not_requested"
        )
        fetch.assert_called_once()

    def test_parent_selects_only_completed_pairs_rejects_broken_comparison(self):
        row = {
            "event": "reader_verifier_pair",
            "group": "earlier_period",
            "post_id": "1",
            "crh_published": "later",
            "context": "available",
            "shared_returned": 1,
            "verdicts": {k: dict.fromkeys(ARMS, False) for k in ("first_crh", "other")},
        }
        missing = {
            "event": "reader_verifier_pair",
            "group": "later_period",
            "post_id": "2",
            "context": "unavailable",
        }
        result = {
            "event": "reader_verifier_result",
            "groups": {
                "earlier_period": summarize([row]),
                "later_period": summarize([missing]),
            },
        }
        trace = [
            {
                "event": "reader_verifier_sample",
                "selected": {"earlier_period": ["1"], "later_period": ["2"]},
            },
            row,
            missing,
            result,
        ]
        with TemporaryDirectory() as temp:
            path = Path(temp) / "replay.jsonl"
            path.write_text("".join(json.dumps(item) + "\n" for item in trace))
            self.assertEqual(
                parent_cases(path)[1],
                {"earlier_period": {"1": "later"}, "later_period": {}},
            )
            del row["verdicts"]["other"]["standard"]
            path.write_text("".join(json.dumps(item) + "\n" for item in trace))
            with self.assertRaises(ValueError):
                parent_cases(path)

    @patch("diagnose_reader_media.get_grok_search_json_response")
    @patch(
        "diagnose_reader_media.fetch_excerpt", return_value={"excerpt": "public words"}
    )
    def test_diagnosis_can_accept_or_reject_and_never_sees_reader_grade(
        self, fetch, judge
    ):
        judge.side_effect = [{"finding": "supported"}, {"finding": "invalid"}]
        images = (("Original post attachment (photo).", "https://pbs.twimg.com/photo"),)
        result = inspect_post(
            "1", {"first_crh": "One draft", "other": "Another draft"}, images, "model"
        )
        self.assertEqual(result, {"first_crh": "supported", "other": "diagnosis_error"})
        for c in judge.call_args_list:
            self.assertNotIn("first_crh", c.args[0])
            self.assertTrue(
                ("One draft" in c.args[0]) != ("Another draft" in c.args[0])
            )
            self.assertEqual(c.kwargs["images"], images)
