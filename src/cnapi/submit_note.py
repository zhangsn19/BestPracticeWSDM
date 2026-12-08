import json
import subprocess
from typing import Any, Dict

from .submission_error import from_xurl
from .xurl_util import run_xurl

from data_models import ProposedMisleadingNote


def submit_note(
    note: ProposedMisleadingNote,
    test_mode: bool = True,
    verbose_if_failed: bool = False,
) -> Dict[str, Any]:
    """
    Submit a note to the Community Notes API. For more details, see:
    https://docs.x.com/x-api/community-notes/introduction
    """
    payload = {
        "test_mode": test_mode,
        "post_id": note.post_id,
        "info": {
            "text": note.note_text,
            "classification": "misinformed_or_potentially_misleading",
            "misleading_tags": [tag.value for tag in note.misleading_tags],
            "trustworthy_sources": True,
        },
    }

    cmd = [
        "xurl",
        "-X",
        "POST",
        "/2/notes",
        "-d",
        json.dumps(payload),
    ]

    try:
        return run_xurl(cmd, verbose_if_failed=verbose_if_failed)
    except subprocess.CalledProcessError as exc:
        if (problem := from_xurl(exc.stdout)) is not None:
            raise problem from exc
        raise
