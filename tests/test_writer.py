from unittest import TestCase
from unittest.mock import patch

from data_models import Media, Post, PostWithContext
from note_writer.write_note import research_post_and_write_note


class WriterSmokeTest(TestCase):
    def setUp(self):
        self.post = PostWithContext(
            post=Post(
                post_id="fixture",
                author_id="fixture",
                created_at="2026-12-06T00:00:00Z",
                text="The fictional library opens on Monday.",
                media=[],
            )
        )
        self.draft = {
            "decision": "WRITE NOTE",
            "note_text": "The library calendar lists Tuesday. https://example.org/calendar",
            "misleading_tags": ["factual_error"],
        }
        mock = patch("note_writer.write_note.get_grok_search_json_response")
        self.addCleanup(mock.stop)
        self.search = mock.start()

    def test_verified_note_passes(self):
        self.search.side_effect = [self.draft, {"supported": True}]
        result = research_post_and_write_note(self.post)
        self.assertEqual(result.note.note_text, self.draft["note_text"])
        self.assertEqual(self.search.call_count, 2)

    def test_unsupported_note_is_skipped(self):
        self.search.side_effect = [self.draft, {"supported": False}]
        self.assertEqual(
            research_post_and_write_note(self.post).refusal, "DRAFT FAILED EVIDENCE CHECK"
        )

    def test_bad_format_skips_second_search(self):
        for draft in ("No citation", "x" * 281 + " https://example.org/calendar"):
            with self.subTest(draft=draft):
                self.search.reset_mock()
                self.search.return_value = dict(self.draft, note_text=draft)
                result = research_post_and_write_note(self.post)
                self.assertEqual(result.refusal, "DRAFT FAILED FORMAT CHECK")
                self.search.assert_called_once()

    def test_no_note_skips_second_search(self):
        self.search.return_value = {"decision": "NO NOTE NEEDED"}
        self.assertEqual(research_post_and_write_note(self.post).refusal, "NO NOTE NEEDED")
        self.search.assert_called_once()

    def test_provider_failure_never_produces_note(self):
        self.search.side_effect = [self.draft, TimeoutError()]
        result = research_post_and_write_note(self.post)
        self.assertIsNone(result.note)
        self.assertEqual(result.error, "Evidence check failed (TimeoutError)")

    def test_reader_leads_only_reach_research_when_enabled(self):
        self.post.note_request_suggestions = [{"suggestion": "fictional reader observation"}]
        self.search.side_effect = [self.draft, {"supported": True}, self.draft, {"supported": True}]
        self.assertIsNotNone(research_post_and_write_note(self.post).note)
        self.assertIsNotNone(research_post_and_write_note(self.post, use_request_suggestions=True).note)
        prompts = [call.args[0] for call in self.search.call_args_list]
        self.assertEqual(["fictional reader observation" in p for p in prompts], [False, False, True, False])

    def test_visual_trial_checks_same_scoped_media_in_both_passes(self):
        photo = "https://pbs.twimg.com/media/example"
        poster = "https://pbs.twimg.com/ext_tw_video_thumb/example"
        self.post.post.media = [Media(media_key="a", media_type="photo", url=photo),
                                Media(media_key="b", media_type="photo", url="https://example.org/image")]
        self.post.quoted_post = self.post.post.model_copy(update={"media":[
            Media(media_key="c", media_type="video", url="https://video.twimg.com/file",
                  preview_image_url=poster)]})
        self.search.side_effect = [self.draft, {"supported": True}, self.draft, {"supported": False}]
        self.assertIsNotNone(research_post_and_write_note(self.post).note)
        self.assertIsNone(research_post_and_write_note(self.post, use_attached_media=True).note)
        inputs=[c.kwargs["images"] for c in self.search.call_args_list]
        self.assertEqual(inputs[:2], [(), ()])
        self.assertEqual(inputs[2],inputs[3])
        self.assertEqual([entry[1] for entry in inputs[2]],[photo,poster])
        self.assertIn("Quoted post",inputs[2][1][0])
        self.assertIn("preview frame",inputs[2][1][0])
