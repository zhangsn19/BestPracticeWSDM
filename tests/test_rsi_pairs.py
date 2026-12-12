import json
import unittest
from dataclasses import replace
from unittest.mock import patch

import rsi
import rsi_feedback


class PairedFeedbackTests(unittest.TestCase):
    def test_only_observed_disagreements_contribute_to_transitions(self):
        stats = rsi.tally([
            ("unverified", "positive"),
            ("unverified", "positive"),
            ("positive", "nonpositive"),
            ("positive", "positive"),
            ("unverified", "nonpositive"),
            ("positive", "shadow_pending"),
            ("error", "positive"),
            ("positive", "error"),
        ])
        self.assertEqual(stats["recovered_from"], {"unverified": 2})
        self.assertEqual(stats["regressed_to"], {"nonpositive": 1})
        self.assertEqual((stats["wins"], stats["losses"], stats["comparable"]), (2, 1, 5))
        self.assertEqual((stats["incumbent_positive"], stats["challenger_positive"]), (2, 3))
        self.assertEqual(stats["one_sided_sign_p"], 0.5)

    def test_history_keeps_screen_and_confirmation_separate(self):
        db = rsi.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("INSERT INTO experiments VALUES(1,'model',NULL,'a','b','quality','public')")
        db.executemany("INSERT INTO pairs VALUES('model',?,1,?,?,?)", [
            ("1", "screen", "unverified", "positive"),
            ("2", "confirm", "positive", "nonpositive"),
        ])
        trial = rsi.experiment_history(db, "model", "public")[0]
        self.assertEqual(trial["incumbent"], "a")
        self.assertEqual(trial["screen"]["recovered_from"], {"unverified": 1})
        self.assertEqual(trial["confirmation"]["recovered_from"], {})
        self.assertEqual(trial["confirmation"]["regressed_to"], {"nonpositive": 1})

    @patch("rsi_feedback.get_grok_search_json_response")
    def test_design_filters_only_tried_switches_for_this_incumbent(self, model):
        base = rsi.ResearchStrategy("current", open_citations=True)
        tried = {
            replace(base, reader_query=True),
            replace(base, instruction="older", open_citations=False),
        }
        model.return_value = {"dimension": "open_citations", "change": "off", "hypothesis": "Test cost"}
        encoded, _, _ = rsi_feedback.design(base, tried, [], {}, {}, [])
        prompt, schema = model.call_args.args
        choices = schema["properties"]["dimension"]["enum"]
        self.assertNotIn("reader_query", choices)
        self.assertNotIn("image_query", choices)
        self.assertIn("open_citations", choices)
        brief = json.loads(prompt[prompt.index('{"incumbent"'):])
        self.assertEqual(brief["available_switch_changes"]["open_citations"], "off")
        self.assertFalse(rsi.ResearchStrategy.decode(encoded).open_citations)

    @patch("rsi_feedback.get_grok_search_json_response")
    def test_all_switches_exhausted_still_allows_new_text(self, model):
        base = rsi.ResearchStrategy("current")
        switches = (*rsi_feedback.DIMENSIONS, "use_attached_media", "image_query")
        tried = {replace(base, **{name: True}) for name in switches if isinstance(getattr(base, name), bool)}
        model.return_value = {"dimension": "instruction", "change": "Check dates", "hypothesis": "Reduce date errors"}
        rsi_feedback.design(base, tried, [], {}, {}, [], compare_media=True)
        choices = model.call_args.args[1]["properties"]["dimension"]["enum"]
        self.assertCountEqual(choices, ["instruction", "search_recipe"])
