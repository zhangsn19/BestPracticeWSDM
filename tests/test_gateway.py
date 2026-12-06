from unittest import TestCase
from unittest.mock import patch

from note_writer.llm_util import get_grok_search_json_response


class GatewayTest(TestCase):
    @patch.dict("os.environ", {"NOTE_MODEL_BASE_URL": "https://example.org/v1"})
    @patch("note_writer.llm_util._make_request")
    def test_formats_completed_search_answer(self, request):
        request.side_effect = [
            "The cited page supports the note: https://example.org/source",
            '```json\n{"supported": true}\n```',
        ]
        self.assertEqual(get_grok_search_json_response("Review draft", {}), {"supported": True})
        self.assertIn("tools", request.call_args_list[0].args[0])
        self.assertNotIn("tools", request.call_args_list[1].args[0])

    @patch.dict("os.environ", {"NOTE_MODEL_BASE_URL": "https://example.org/v1"})
    @patch("note_writer.llm_util._make_request")
    def test_search_only_response_is_not_rewritten(self, request):
        request.return_value = "grok 本次只完成了搜索、没有生成回答，请重试。"
        with self.assertRaises(ValueError):
            get_grok_search_json_response("Review draft", {})
        request.assert_called_once()
