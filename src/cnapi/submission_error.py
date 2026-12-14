"""Read actionable metadata from X create-Note error responses."""

import json
import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

POST_INELIGIBLE = "The post is ineligible to write a note via API call."
POST_FULL = "Failed to create a note. The number of AI API notes on this post has reached limit."
PROBLEM = re.compile(r"https://api\.(?:twitter|x)\.com/2/problems/([a-z0-9-]{1,80})")
ACCOUNT_PROBLEMS = {"client-forbidden", "usage-capped", "rate-limit-exceeded"}


class SubmissionError(RuntimeError):
    def __init__(self, status, body, headers=None):
        super().__init__(f"X Community Notes API returned HTTP {status}")
        self.status = status
        problem = body if isinstance(body, dict) else {}
        match = PROBLEM.fullmatch(str(problem.get("type", "")))
        self.problem = match[1] if match else None
        errors = problem.get("errors")
        items = [problem] + ([e for e in errors[:4] if isinstance(e, dict)] if isinstance(errors, list) else [])
        # Save only the provider's explanatory fields to the private writer trace.
        self.messages = list(dict.fromkeys(
            " ".join(value.split())[:400] for item in items for field in ("title", "detail", "message")
            if isinstance(value := item.get(field), str) and value.strip()
        ))
        self.codes = list(dict.fromkeys(item["code"] for item in items if type(item.get("code")) is int))
        headers = {k.lower(): v for k, v in (headers or {}).items()}
        exhausted = headers.get("x-rate-limit-remaining") == "0"
        self.retry_at = None
        if status in (401, 403, 429):
            # A reset header accompanies successful writes too. Use it only for a limit.
            wait_headers = headers if status == 429 or exhausted else {"retry-after": headers.get("retry-after", "")}
            self.retry_at = retry_time(wait_headers)
        # The generic not-authorized-for-resource problem can also indicate an account allowlist.
        self.full_post = (status == 403 and POST_FULL in self.messages
                          and set(self.messages) <= {POST_FULL, "Forbidden"} and not self.codes
                          and self.problem not in ACCOUNT_PROBLEMS and self.retry_at is None and not exhausted)
        self.post_specific = self.full_post or (
            status == 403
            and POST_INELIGIBLE in self.messages
            and self.problem not in ACCOUNT_PROBLEMS
            and self.retry_at is None and not exhausted
        )
        generic = {"forbidden", "you are forbidden to perform this action", "forbidden resource"}
        self.generic_forbidden = (
            status == 403 and bool(problem) and not self.codes and not exhausted and self.retry_at is None
            and problem.get("type") in (None, "about:blank")
            and all(message.lower().rstrip(".") in generic for message in self.messages)
        )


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
