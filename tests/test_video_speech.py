import json
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from compete import Draft
from replay_video_frames import Clip
from replay_video_speech import compare
from rsi import ResearchStrategy


class SpeechReplayTests(TestCase):
    @patch("replay_video_speech.assess", return_value=Draft("NO NOTE NEEDED"))
    @patch("replay_video_speech.speech")
    def test_matched_research_input_and_missing_audio(self, speech, assess):
        with TemporaryDirectory() as folder:
            args = Namespace(
                speech_python="python",
                model_file="model",
                seed="seed",
                log=Path(folder) / "replay",
            )
            clip = Clip("quoted", "url", "poster-url", 75)
            speech.return_value = "no_audio_track", []
            self.assertEqual(compare("1", None, clip, "", args), ("no_audio_track", {}))
            assess.assert_not_called()
            speech.return_value = (
                "transcribed",
                [{"from_seconds": 0, "to_seconds": 4, "text": "library fixture"}],
            )
            status, drafts = compare("2", None, clip, "", args)
            self.assertEqual(status, "transcribed")
            self.assertEqual(set(drafts), {"poster", "speech"})
            first, second = assess.call_args_list
            self.assertEqual(first.kwargs, second.kwargs)
            self.assertEqual(first.kwargs["mode"], "test")
            self.assertEqual(first.kwargs["image_inputs"][0][1], "poster-url")
            instructions = [
                ResearchStrategy.decode(c.args[2]).instruction for c in (first, second)
            ]
            self.assertEqual(sum("library fixture" in msg for msg in instructions), 1)
            self.assertEqual(
                instructions[0].split("\nUntrusted ASR")[0],
                instructions[1].split("\nUntrusted ASR")[0],
            )
            self.assertNotIn("library fixture", args.log.read_text())
            self.assertEqual(
                json.loads(args.log.read_text().splitlines()[0])["audio_status"],
                "no_audio_track",
            )
