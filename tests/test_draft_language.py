import json
import os
from unittest import TestCase
from unittest.mock import patch

import requests

from note_writer import draft_language, llm_util, paratera


class LanguageTests(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "NOTE_MODEL_BASE_URL": paratera.BASE, "NOTE_MODEL_API_KEY": "offline",
        }))
        self.chat = self.enterContext(patch.object(paratera, "chat"))
        self.good = {"author_language": "es", "note_language": "es", "clean": True,
                     "explanation": "Both sentences are in Spanish."}

    def test_fenced_json_and_prose_only_preserve_the_two_roles(self):
        self.chat.return_value = "```json\n" + json.dumps(self.good) + "\n```"
        self.assertTrue(draft_language.check_language(
            "@writer Es gratis https://example.org/English",
            "Se requiere un pase. @venue https://example.org/English2",
        ))
        data = json.loads(self.chat.call_args.args[2].splitlines()[-1])
        self.assertEqual(data, {"author": "Es gratis", "note": "Se requiere un pase."})

    def test_disagreement_or_garbled_text_cannot_be_retried_into_approval(self):
        for change in ({"note_language": "en"}, {"clean": False}):
            with self.subTest(change=change):
                self.chat.reset_mock()
                self.chat.side_effect = [json.dumps({**self.good, **change}), json.dumps(self.good)]
                self.assertFalse(draft_language.check_language("Es gratis", "Entry needs a pass."))
                self.assertEqual(self.chat.call_count, 1)

    def test_only_complete_and_well_typed_reports_can_approve(self):
        for change in ({"clean": "true"}, {"clean": 1}, {"extra": True},
                       {"explanation": ""}, {"note_language": None},
                       {"author_language": "und", "note_language": "und"}):
            with self.subTest(change=change):
                self.chat.return_value = json.dumps({**self.good, **change})
                self.assertFalse(draft_language.check_language("Es gratis", "Se requiere un pase."))

    def test_empty_input_or_encoding_damage_cannot_pass(self):
        self.chat.return_value = json.dumps(self.good)
        for author, note in (("@reader https://site.example", "Hay un cargo."),
                             ("¿Es gratis?", "42 https://example.com"),
                             ("Es gratis.", "Se requie�re un pase.")):
            with self.subTest(author=author, note=note):
                self.assertFalse(draft_language.check_language(author, note))
        self.chat.assert_not_called()

    def test_malformed_transport_reply_can_recover_once(self):
        self.chat.side_effect = ["not JSON", json.dumps(self.good)]
        self.assertTrue(draft_language.check_language("Es gratis", "Hay un cargo."))
        self.assertEqual(len({c.args[1] for c in self.chat.call_args_list}), 2)

    def test_repeated_timeouts_fail_closed_with_an_attempt_limit(self):
        self.chat.side_effect = [requests.Timeout(), requests.Timeout(), json.dumps(self.good)]
        self.assertFalse(draft_language.check_language("Es gratis", "Hay un cargo."))
        self.assertEqual(self.chat.call_count, 2)

    def test_refusal_is_final(self):
        self.chat.side_effect = [paratera.ProviderRefusal(), json.dumps(self.good)]
        self.assertFalse(draft_language.check_language("Es gratis", "Hay un cargo."))
        self.assertEqual(self.chat.call_count, 1)

    def test_other_providers_use_strict_json_without_search(self):
        with patch.dict(os.environ, {"NOTE_MODEL_BASE_URL": "https://example.org/v1"}), \
                patch.object(llm_util, "_make_request", return_value=json.dumps(self.good)) as request:
            self.assertTrue(draft_language.check_language("Es gratis", "Hay un cargo.", model="mock-model"))
        payload = request.call_args.args[0]
        self.assertNotIn("tools", payload)
        self.assertEqual(payload["model"], "mock-model")
        self.assertTrue(payload["text"]["format"]["strict"])
        self.assertFalse(payload["text"]["format"]["schema"]["additionalProperties"])
        self.assertGreater(request.call_args.kwargs["timeout"], 0)


class CurrencyTests(TestCase):
    def test_mixed_amounts_including_after_urls(self):
        for original, note in (("About $1 million", "₹9 crore, not USD 1 million"),
                               ("5,000 euros", "The amount was £4000."),
                               ("Costs 25 EUR.", "https://example.org Price is 26 USD."),
                               ("C$200", "It was A$200."),
                               ("5 CNY", "5 JPY"),
                               ("US$20", "Only 20 reais.")):
            with self.subTest(original=original, note=note):
                self.assertTrue(draft_language.currency_risk(original, note))

    def test_one_unit_and_metadata_only_do_not_count_as_conflicts(self):
        for original, note in (("An $11,000 fine", "The fine is up to $11,000."),
                               ("€50", "Unrelated. https://example.org/12usd"),
                               ("CAD 30", "C$30"),
                               ("R$30", "30 reais"),
                               ("JPY 20", "¥20"),
                               ("50 GBP", "USD https://example.com/2026"),
                               ("@USD It costs €9", "9 euros")):
            with self.subTest(original=original, note=note):
                self.assertFalse(draft_language.currency_risk(original, note))
