"""Temporary OAuth 1.0a transport for existing X apps."""

import base64
import hashlib
import hmac
import os
import time
import uuid
from urllib.parse import parse_qsl, quote, urlsplit, urlunsplit

import requests

from cnapi.submission_error import POST_INELIGIBLE, SubmissionError

ENV_KEYS = ("X_API_KEY", "X_API_KEY_SECRET", "X_ACCESS_TOKEN", "X_ACCESS_TOKEN_SECRET")


INELIGIBLE_DETAIL = POST_INELIGIBLE


class IneligibleEvaluationError(RuntimeError):
    """X declined the evaluation because this particular post is ineligible."""


def enabled() -> bool:
    return os.getenv("X_AUTH_MODE") == "oauth1"


def check_ready() -> str | None:
    missing = [key for key in ENV_KEYS if not os.getenv(key)]
    return f"Missing OAuth 1.0a variables: {', '.join(missing)}" if missing else None


def _escape(value: str) -> str:
    return quote(value, safe="")


def _header(method: str, url: str, credentials: tuple[str, str, str, str]) -> str:
    key, secret, token, token_secret = credentials
    auth = {
        "oauth_consumer_key": key,
        "oauth_token": token,
        "oauth_nonce": uuid.uuid4().hex,
        "oauth_timestamp": str(int(time.time())),
        "oauth_version": "1.0",
        "oauth_signature_method": "HMAC-SHA1",
    }
    parsed = urlsplit(url)
    base_url = urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))
    pairs = list(auth.items()) + parse_qsl(parsed.query, keep_blank_values=True)
    encoded = sorted((_escape(k), _escape(v)) for k, v in pairs)
    parameters = "&".join(f"{k}={v}" for k, v in encoded)
    message = "&".join(map(_escape, (method, base_url, parameters)))
    signing_key = f"{_escape(secret)}&{_escape(token_secret)}"
    signature = hmac.new(signing_key.encode(), message.encode(), hashlib.sha1).digest()
    auth["oauth_signature"] = base64.b64encode(signature).decode()
    return "OAuth " + ", ".join(f'{key}="{_escape(value)}"' for key, value in auth.items())


def request(args: list[str]) -> dict:
    # Support read-only API lookups and the starter's note submission client.
    if len(args) == 1:
        method, path, body = "GET", args[0], None
    elif len(args) == 5 and args[:2] == ["-X", "POST"] and args[3] == "-d":
        method, path, body = "POST", args[2], args[4]
    else:
        raise ValueError("Unsupported X API command")
    post_lookup = method == "GET" and path.startswith(("/2/tweets?", "/2/tweets/search/recent?"))
    if not post_lookup and path != "/2/notes" and not path.startswith(("/2/notes/", "/2/notes?")):
        raise ValueError("Expected an X Community Notes request or a read-only post lookup")

    credentials = tuple(os.environ[key] for key in ENV_KEYS)
    url = "https://api.x.com" + path
    response = requests.request(
        method, url, data=body, timeout=30, allow_redirects=False,
        headers={"Authorization": _header(method, url, credentials), "Content-Type": "application/json"},
    )
    if response.status_code == 403 and path == "/2/notes/evaluate":
        try:
            problem = response.json()
        except ValueError:
            problem = None
        if isinstance(problem, dict) and problem.get("detail") == INELIGIBLE_DETAIL:
            raise IneligibleEvaluationError("X Community Notes API returned HTTP 403 on an ineligible post")
    if not 200 <= response.status_code < 300:
        if method == "POST" and path == "/2/notes":
            try:
                problem = response.json()
            except ValueError:
                problem = None
            raise SubmissionError(response.status_code, problem, response.headers)
        raise RuntimeError(f"X Community Notes API returned HTTP {response.status_code}")
    return response.json()
