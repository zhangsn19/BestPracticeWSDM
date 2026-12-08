"""Read actionable metadata from X create-Note error responses."""

import json
import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

POST_INELIGIBLE = "The post is ineligible to write a note via API call."
PROBLEM = re.compile(r"https://api\.(?:twitter|x)\.com/2/problems/([a-z0-9-]{1,80})")
ACCOUNT_PROBLEMS = {"client-forbidden", "usage-capped", "rate-limit-exceeded"}


class SubmissionError(RuntimeError):
    def __init__(self, status, body, headers=None):
        super().__init__(f"X Community Notes API returned HTTP {status}")
        self.status = status
        problem = body if isinstance(body, dict) else {}
        match = PROBLEM.fullmatch(str(problem.get("type", "")))
        self.problem = match[1] if match else None
        # The generic not-authorized-for-resource problem can also indicate an account allowlist.
        self.post_specific = (
            status == 403
            and problem.get("detail") == POST_INELIGIBLE
            and self.problem not in ACCOUNT_PROBLEMS
        )
        self.retry_at = retry_time(headers or {}) if status == 429 else None


def retry_time(headers):
    now = datetime.now(UTC).timestamp()
    value = headers.get("retry-after", "").strip()
    if value.isascii() and value.isdecimal() and len(value) <= 10:
        return now + int(value)
    if value:
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo and date.timestamp() > now:
                return date.timestamp()
        except (ValueError, OverflowError, TypeError):
            pass
    reset = headers.get("x-rate-limit-reset", "").strip()
    if reset.isascii() and reset.isdecimal() and len(reset) <= 11 and int(reset) > now:
        return float(reset)
    return None


def from_xurl(output):
    try:
        data = json.loads(output)
    except (ValueError, TypeError, UnicodeError):
        return None
    if (
        isinstance(data, dict)
        and type(data.get("status")) is int
        and 400 <= data["status"] < 600
    ):
        return SubmissionError(data["status"], data)
    return None
