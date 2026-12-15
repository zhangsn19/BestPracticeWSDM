"""A small historical prior for research order, independent of topic or author."""

import json
import math
import re
from functools import cache
from pathlib import Path

from post_cohorts import prose


def features(text):
    """Use only structure visible before drafting. No vocabulary, identifiers or engagement."""
    body = prose(text)
    tokens = re.findall(r"\w+", body.casefold())
    return {
        "length": math.log1p(len(body)),
        "tokens": math.log1p(len(tokens)),
        "numbers": math.log1p(len(re.findall(r"\d+", body))),
        "mentions": math.log1p(body.count("@")),
        "hashtags": math.log1p(body.count("#")),
        "questions": math.log1p(len(re.findall(r"[?？]", body))),
        "exclamations": math.log1p(len(re.findall(r"[!！]", body))),
        "variety": len(set(tokens)) / max(1, len(tokens)),
        "uppercase": sum(c.isupper() for c in body) / max(1, len(body)),
    }


@cache
def load():
    return json.loads(Path(__file__).with_name("post_prior.json").read_text(encoding="utf8"))


def estimate(text, fit):
    if not fit["active"] or not prose(text):
        return fit["baseline"]
    weights = fit["weights"]
    logit = fit["intercept"] + sum(weights[k] * x for k, x in features(text).items())
    return 1 / (1 + math.exp(-logit))
