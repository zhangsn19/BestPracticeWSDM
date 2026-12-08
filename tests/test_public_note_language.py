import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from public_note_language import review_audit


class LanguageReviewTests(TestCase):
    def test_both_blind_orders_must_confirm_languages_and_keep_missing_outcomes(self):
        rows = [
            {
                "post": str(i),
                "a_text": "English words https://secret.test/a",
                "b_text": "Palabras en español",
                "a_lang": "en",
                "b_lang": "es",
                "a_crh": None,
                "b_crh": True,
            }
            for i in range(2)
        ]
        rows[1]["b_text"] = "Other English words"
        seen = []

        def judge(prompt, schema, **kwargs):
            payload = json.loads(prompt.splitlines()[-1])
            self.assertNotIn("secret.test", prompt)
            self.assertFalse(kwargs["search"])
            seen.append(payload)
            return {
                k: {
                    side: "es" if text.startswith("Palabras") else "en"
                    for side, text in pair.items()
                }
                | {"equivalent": "uncertain"}
                for k, pair in payload.items()
            }

        with TemporaryDirectory() as directory:
            path = Path(directory) / "private.json"
            path.write_text(json.dumps({"snapshot": "2026-12-06", "pairs": rows}))
            with patch(
                "note_writer.llm_util.get_grok_search_json_response", side_effect=judge
            ):
                report = review_audit(path, "judge")
        for k, pair in seen[0].items():
            self.assertEqual(pair["A"], seen[1][k]["B"])
            self.assertEqual(pair["B"], seen[1][k]["A"])
        self.assertEqual(report["counts"]["languages_confirmed"], 1)
        self.assertEqual(report["counts"]["different_from_detector"], 1)
        self.assertEqual(report["counts"]["equivalent_uncertain"], 1)
        self.assertFalse(report["confirmed_outcomes"])
