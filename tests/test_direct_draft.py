import json
from datetime import UTC, datetime
from unittest import TestCase
from unittest.mock import call, patch

import requests

from data_models import Media, Post, PostWithContext
from note_writer import direct_draft as direct


def item(pid, text):
    return Post(post_id=pid, author_id=pid, text=text, created_at=datetime.now(UTC), media=[])


class DirectDraftTests(TestCase):
    def setUp(self):
        self.post = PostWithContext(
            post=item("3", "All residents can enter. https://t.co/example"),
            quoted_post=item("2", "Guests enter for free."),
            in_reply_to_post=item("1", "The hall opens at six."),
        )
        self.url = "https://venue.example/rules"
        self.source = "The hall is open. Only pass holders may enter. Bags are allowed."
        self.reply = {
            "abstain": False, "key": "0", "author_span": "All residents can enter.",
            "source_span": "Only pass holders may enter.", "event_link": "same_context",
            "reason": "The venue requires a pass even for residents.",
            "prose": "Entry requires a pass.", "tag": "missing_important_context",
        }
        self.read = self.enterContext(patch.object(direct.paratera, "read_page", return_value=self.source))
        self.base = self.enterContext(patch.object(direct.llm_util, "_base_url",
                                                   return_value=direct.llm_util.DEFAULT_BASE_URL))
        self.ask = self.enterContext(patch.object(direct.llm_util, "get_grok_search_json_response",
                                                  return_value=self.reply))
        self.verify = self.enterContext(patch.object(direct, "_verify_note", return_value=True))

    def propose(self, urls=None):
        return direct.propose_from_sources(self.post, [self.url] if urls is None else urls, model="test-model")

    def test_only_readable_supplied_page_can_be_cited_and_verified(self):
        self.post.post.media.append(Media(media_key="m", media_type="photo", url="https://pbs.twimg.com/p.jpg"))
        first = "https://archive.example/missing"
        self.read.side_effect = [None, self.source]
        self.reply["key"] = "1"
        note = self.propose([first, first, self.url, "https://other.example/"])
        self.assertEqual(self.read.call_args_list, [call(first, self.post.post.text), call(self.url, self.post.post.text)])
        self.assertEqual(note.note_text, "Entry requires a pass. " + self.url)
        self.assertEqual(note.post_id, "3")
        self.assertEqual(note.misleading_tags, ["missing_important_context"])
        prompt = json.loads(self.ask.call_args.args[0].splitlines()[-1])
        self.assertEqual(prompt["author"], self.post.post.text)
        self.assertEqual(prompt["quote"], self.post.quoted_post.text)
        self.assertEqual(prompt["parent"], self.post.in_reply_to_post.text)
        self.assertEqual(prompt["pages"], {"1": {"url": self.url, "text": self.source}})
        self.assertFalse(self.ask.call_args.kwargs["search"])
        self.assertEqual(self.ask.call_args.kwargs["model_override"], "test-model")
        self.verify.assert_called_once()
        args, kwargs = self.verify.call_args
        self.assertEqual(args[1], note.note_text)
        self.assertEqual(args[2][0][1], self.post.post.media[0].url)
        self.assertTrue(kwargs["open_citations"])
        self.assertEqual(kwargs["model"], "test-model")
        self.assertEqual(kwargs["source_records"][0]["url"], self.url)

    def test_abstentions_unlinked_incidents_and_invalid_spans_are_not_drafts(self):
        for change in (
            {"abstain": True}, {"author_span": self.post.quoted_post.text},
            {"author_span": self.post.in_reply_to_post.text}, {"author_span": "https://t.co/example"},
            {"source_span": "The hall is open. Bags are allowed."}, {"source_span": 5},
            {"event_link": "unlinked"}, {"event_link": "unresolved"}, {"key": "1"},
            {"prose": "@person All wrong."}, {"prose": "See https://else.example"},
            {"prose": "A"*251}, {"tag": "other"}, {"reason": ""}, {"author_span": None},
        ):
            with self.subTest(change=change):
                self.ask.return_value = self.reply | change
                self.assertIsNone(self.propose())
        self.verify.assert_not_called()

    def test_reject_excerpt_from_different_page(self):
        self.read.side_effect = ["Doors open at six.", self.source]
        self.assertIsNone(self.propose([self.url, "https://other.example/"]))
        self.verify.assert_not_called()

    def test_no_splicing_disjoint_paragraphs_or_clipping_quantities(self):
        self.read.return_value = "Admission costs 12500.\nMinors may enter free."
        for span in ("costs 12500. Minors", "2500."):
            with self.subTest(span=span):
                self.reply["source_span"] = span
                self.assertIsNone(self.propose())
        self.verify.assert_not_called()

    def test_foreign_source_keeps_original_prose_language_and_exact_attribution(self):
        self.read.return_value = "Veranstalter: Einlass nur mit Pass."
        self.reply["source_span"] = "Einlass nur mit Pass."
        self.reply["prose"] = "The organizer requires a pass for entry."
        self.assertEqual(self.propose().note_text, self.reply["prose"] + " " + self.url)
        self.reply["source_span"] = "Entry with a pass only."
        self.assertIsNone(self.propose())
        self.verify.assert_called_once()

    def test_no_source_or_unsafe_source_never_calls_model(self):
        self.assertIsNone(self.propose(["http://insecure.example", self.url + " https://untrusted.example"]))
        self.read.assert_not_called()
        self.read.return_value = None
        self.assertIsNone(self.propose())
        self.ask.assert_not_called()

    def test_native_verification_veto_stands_and_errors_are_isolated(self):
        self.verify.return_value = False
        self.assertIsNone(self.propose())
        self.verify.side_effect = requests.Timeout()
        self.assertIsNone(self.propose())
        self.ask.return_value = {}
        self.assertIsNone(self.propose())
        self.assertEqual(self.verify.call_count, 2)

    def test_paratera_uses_dedicated_reader_and_fenced_json_parser(self):
        self.base.return_value = direct.paratera.BASE
        with patch.object(direct.llm_util, "model_api_key", return_value="fixture"), \
                patch.object(direct.paratera, "chat") as chat:
            chat.return_value = "```json\n" + json.dumps(self.reply) + "\n```"
            self.assertEqual(self.propose().post_id, "3")
            self.assertEqual(chat.call_args.args[:2], ("fixture", "GLM-5.1"))
            self.assertEqual(self.verify.call_args.kwargs["model"], "test-model")
            chat.return_value = "{broken"
            self.assertIsNone(self.propose())
            self.verify.assert_called_once()
            self.ask.assert_not_called()
