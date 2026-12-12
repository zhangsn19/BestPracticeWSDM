"""Pre-draft signals shared by the monthly archive study and quota ranking."""

import json
import re
import unicodedata
from functools import cache
from math import dist
from pathlib import Path

LINK = re.compile(r"(?:https?://|(?:pic\.)?(?:twitter|x)\.com/)\S+", re.I)
SIGNALS = {
    "news": r"\b(?:breaking|just in|urgent|alert|última hora|urgente|速報)\b|突发|速報",
    "media": r"\b(?:video|footage|clip|pictures?|photos?|image|deepfake|ai|imagen|foto|vídeo)\b|视频|照片|動画|画像",
    "politics": r"\b(?:trump|president|senate|vote|election|congress|government|minister|democrats?|republicans?|presidente|gobierno)\b|大統領|政府|選挙",
    "money": r"[$£€¥%]|\b(?:million|billion|trillion|percent|dollars?|inflation|price|prices|gdp|tax|market)\b|万|億",
    "sports": r"\b(?:football|match|league|goal|team|player|game|nba|nfl|cup|season|fútbol)\b|試合|選手",
    "record": r"\b(?:report|study|research|according|official|court|law|data|announced|says|said|según|informe)\b|報告|調査|発表|声明",
    "number": r"\d",
    "quotation": r'["“”«»「」]',
    "question": r"[?？]",
}
PATTERNS = tuple(re.compile(pattern, re.I) for pattern in SIGNALS.values())


def prose(text):
    clean = LINK.sub(" ", unicodedata.normalize("NFKC", text))
    return " ".join(clean.split())


def features(text):
    body = prose(text)
    return [int(bool(pattern.search(body))) for pattern in PATTERNS]


@cache
def monthly_fit():
    path = Path(__file__).with_name("post_cohorts_20261211.json")
    data = json.loads(path.read_text(encoding="utf8"))
    if data["signals"] != list(SIGNALS):
        raise ValueError("Feature order differs from archived cluster fit")
    return data


def cluster(text, fit):
    if len(prose(text)) < 12:
        return None
    values = features(text)
    centers = fit["clusters"]
    return min(range(len(centers)), key=lambda i: dist(values, centers[i]["center"]))


def rank_pool(pool, visible, fit):
    """Only compare posts tied on evidence, freshness, retries, sources and reach band."""
    baseline = sorted(pool, reverse=True)
    labels = {row[-1]: cluster(visible[row[-1]].post.text, fit) for row in baseline}

    def priority(row):
        level, *conditions, impressions, created, pid = row
        boost = level >= 2 and labels[pid] == fit["numeric"]
        return level, *conditions, impressions.bit_length(), boost, impressions, created, pid

    proposed = sorted(baseline, key=priority, reverse=True)
    return baseline, proposed, labels
