import json
import os
import re
from urllib.parse import urlsplit

import requests


DEFAULT_BASE_URL = "https://api.x.ai/v1"


def _base_url() -> str:
    base = os.getenv("NOTE_MODEL_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    parsed = urlsplit(base)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.query or parsed.fragment:
        raise ValueError("NOTE_MODEL_BASE_URL must be an HTTPS API base URL")
    return base


def model_api_key() -> str | None:
    if _base_url() == DEFAULT_BASE_URL:
        return os.getenv("XAI_API_KEY")
    return os.getenv("NOTE_MODEL_API_KEY")


def _make_request(payload: dict) -> str:
    """
    Call the xAI Responses API and return the output text.
    Currently extremely simple and includes no retry logic.
    """
    responses_url = _base_url() + "/responses"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {model_api_key()}",
    }
    response = requests.post(responses_url, headers=headers, json=payload, timeout=90, allow_redirects=False)
    if response.status_code != 200:
        raise RuntimeError(f"Model API returned HTTP {response.status_code}")
    data = response.json()
    if data.get("output_text"):
        return data["output_text"]
    return "".join(
        block.get("text", "")
        for item in data.get("output", [])
        if item.get("type") == "message"
        for block in item.get("content", [])
        if block.get("type") == "output_text"
    )


def get_grok_search_json_response(
    prompt: str,
    schema: dict,
    model: str = "grok-4.3",
) -> dict:
    """
    One call that lets Grok search the web and X, and answer with JSON
    matching `schema`.
    """
    custom_gateway = _base_url() != DEFAULT_BASE_URL
    if custom_gateway:
        prompt += "\nReturn only a JSON object matching this schema: " + json.dumps(schema)

    payload = {
        "model": os.getenv("NOTE_MODEL_NAME", model),
        "input": [{"role": "user", "content": prompt}],
        "tools": [
            {"type": "web_search", "enable_image_understanding": True},
            {
                "type": "x_search",
                "enable_image_understanding": True,
                "enable_video_understanding": True,
            },
        ],
        "text": {
            "format": {"type": "json_schema", "name": "note", "schema": schema, "strict": True}
        },
        "store": False,
    }
    result = _make_request(payload).strip()
    if custom_gateway:
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", result, re.DOTALL)
        if fenced:
            result = fenced.group(1)
    parsed = json.loads(result)
    if not isinstance(parsed, dict):
        raise ValueError("Model response must be a JSON object")
    return parsed
