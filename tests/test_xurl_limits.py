import subprocess
from unittest import TestCase
from unittest.mock import patch

import check_scores
from cnapi import xurl_util


class XurlLimitsTests(TestCase):
    def test_xurl_bounds_default_wait_and_honors_explicit_timeout(self):
        cmd = ["xurl", "/2/tweets?ids=1"]
        with (
            patch.object(xurl_util.legacy_auth, "enabled", return_value=False),
            patch.object(subprocess, "run", return_value=subprocess.CompletedProcess(cmd, 0, "{}")) as run,
        ):
            xurl_util.run_xurl(cmd)
            xurl_util.run_xurl(cmd, timeout=7)
        self.assertEqual([call.kwargs["timeout"] for call in run.call_args_list], [40, 7])

    def test_repeated_token_rejects_incomplete_account_history(self):
        pages = [
            {"data": [{"id": "1"}], "meta": {"next_token": "a"}},
            {"data": [{"id": "2"}], "meta": {"next_token": "b"}},
            {"data": [{"id": "3"}], "meta": {"next_token": "a"}},
            {"data": []},
        ]
        with patch.object(check_scores, "run_xurl", side_effect=pages), self.assertRaises(ValueError):
            check_scores.get_notes_written(test_mode=False)
