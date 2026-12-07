from unittest import TestCase
from unittest.mock import Mock, patch

import requests

from note_writer.llm_util import get_grok_search_json_response


class GatewayTest(TestCase):
    @patch("note_writer.llm_util.time.sleep")
    @patch("note_writer.llm_util.requests.post")
    def test_transport_retry_keeps_payload_and_stops_on_definitive_responses(self, post, sleep):
        good=Mock(status_code=200)
        good.json.return_value={"output_text":"{}"}
        post.side_effect=[requests.ConnectionError(),good]
        self.assertEqual(get_grok_search_json_response("verify",{}),{})
        self.assertEqual(post.call_args_list[0],post.call_args_list[1])
        sleep.assert_called_once()
        for errors,expected in (([requests.Timeout(),requests.ConnectionError()],requests.ConnectionError),
                                ([requests.exceptions.SSLError()],requests.exceptions.SSLError),
                                ([Mock(status_code=429)],RuntimeError)):
            post.reset_mock()
            post.side_effect=errors
            with self.assertRaises(expected):
                get_grok_search_json_response("verify",{})
            self.assertEqual(post.call_count,len(errors))
    @patch.dict("os.environ", {"NOTE_MODEL_BASE_URL":"https://example.org/v1"})
    @patch("note_writer.llm_util._make_request")
    def test_unstructured_search_lead_uses_its_own_schema(self, request):
        request.side_effect = ["no attributable source", '{"url":"","finding":""}']
        schema = {"properties": {"url": {}, "finding": {}}}
        self.assertEqual(get_grok_search_json_response("Find a source", schema), {"url":"","finding":""})
        formatting = request.call_args.args[0]
        self.assertIn("empty strings for both fields", formatting["input"][0]["content"])
        self.assertNotIn("tools", formatting)

    @patch.dict("os.environ", {
        "NOTE_MODEL_BASE_URL": "https://example.org/v1",
        "NOTE_MODEL_NAME": "default-verifier",
    })
    @patch("note_writer.llm_util._make_request")
    def test_model_override_is_local_to_call_including_json_reformat(self, request):
        request.side_effect = ["Unformatted research", "{}", "{}"]
        get_grok_search_json_response("Research", {}, model_override="research-model")
        get_grok_search_json_response("Verify", {})
        self.assertEqual(
            [call.args[0]["model"] for call in request.call_args_list],
            ["research-model", "research-model", "default-verifier"],
        )

    @patch.dict(
        "os.environ",
        {
            "NOTE_MODEL_BASE_URL": "https://example.org/v1",
            "NOTE_MODEL_NAME": "gpt-fixture",
        },
    )
    @patch("note_writer.llm_util.requests.post")
    def test_only_completed_page_actions_count_during_verification(self, post):
        post.return_value.status_code = 200
        post.return_value.json.side_effect = [
            {
                "output_text": "Full answer requiring JSON formatting.",
                "output": [
                    {
                        "type": "web_search_call",
                        "status": "completed",
                        "action": {
                            "type": "search",
                            "sources": [{"url": "https://example.org/search-only"}],
                        },
                    },
                    {
                        "type": "web_search_call",
                        "status": "completed",
                        "action": {
                            "type": "open_page",
                            "url": "https://example.org/source",
                        },
                    },
                    {
                        "type": "web_search_call",
                        "status": "failed",
                        "action": {
                            "type": "open_page",
                            "url": "https://example.org/failed",
                        },
                    },
                    {
                        "type": "web_search_call",
                        "status": "completed",
                        "action": {
                            "type": "find_in_page",
                            "url": "https://example.org/table",
                        },
                    },
                ],
            },
            {"output_text": '{"supported": false}'},
        ]
        actions = []
        self.assertEqual(
            get_grok_search_json_response("Verify", {}, page_actions=actions),
            {"supported": False},
        )
        self.assertEqual(
            actions, ["https://example.org/source", "https://example.org/table"]
        )

    @patch.dict("os.environ", {"NOTE_MODEL_BASE_URL": "https://example.org/v1"})
    @patch("note_writer.llm_util._make_request")
    def test_formats_completed_search_answer(self, request):
        request.side_effect = [
            "The cited page supports the note: https://example.org/source",
            '```json\n{"supported": true}\n```',
        ]
        self.assertEqual(
            get_grok_search_json_response("Review draft", {}), {"supported": True}
        )
        self.assertIn("tools", request.call_args_list[0].args[0])
        self.assertNotIn("tools", request.call_args_list[1].args[0])

    @patch.dict("os.environ", {"NOTE_MODEL_BASE_URL": "https://example.org/v1"})
    @patch("note_writer.llm_util._make_request")
    def test_search_only_response_is_not_rewritten(self, request):
        request.return_value = "grok 本次只完成了搜索、没有生成回答，请重试。"
        with self.assertRaises(ValueError):
            get_grok_search_json_response("Review draft", {})
        request.assert_called_once()
