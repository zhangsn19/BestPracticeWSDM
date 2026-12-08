"""Test whether sampled video frames improve verified notes over the same X poster alone."""

import argparse
import base64
import os
import sqlite3
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import dotenv
import requests

import rsi
from cnapi.get_api_eligible_posts import (
    _fetch_posts_eligible_for_notes,
    _parse_posts_eligible_response,
)
from compete import assess
from iterate import record
from public_evidence_retry import source_evidence
from public_image_query import policies_for


@dataclass(frozen=True)
class Clip:
    role: str
    url: str
    poster: str
    seconds: float


def official_url(url, host):
    parts = urlsplit(url or "")
    return parts.scheme == "https" and parts.netloc == host


def first_clip(item, referenced, media):
    context = [("Original post", item)]
    context.extend(
        (ref["type"], referenced[ref["id"]])
        for ref in item.get("referenced_tweets", [])
        if ref["type"] in {"quoted", "replied_to"} and ref["id"] in referenced
    )
    for role, post in context:
        for key in (post.get("attachments") or {}).get("media_keys", []):
            m = media.get(key, {})
            seconds = (m.get("duration_ms") or 0) / 1000
            poster = m.get("preview_image_url")
            if (
                m.get("type") != "video"
                or not 3 <= seconds <= 180
                or not official_url(poster, "pbs.twimg.com")
            ):
                continue
            variants = [
                v
                for v in m.get("variants", [])
                if v.get("content_type") == "video/mp4"
                and official_url(v.get("url"), "video.twimg.com")
            ]
            if variants:
                small = min(variants, key=lambda v: v.get("bit_rate", float("inf")))
                return Clip(role, small["url"], poster, seconds)
    return None


def download_clip(clip, video):
    with requests.get(
        clip.url, stream=True, allow_redirects=False, timeout=(5, 15)
    ) as response:
        if response.status_code != 200:
            raise ValueError("Video unavailable")
        with video.open("wb") as sink:
            for chunk in response.iter_content(64 * 1024):
                if sink.tell() + len(chunk) > 16 * 1024 * 1024:
                    raise ValueError("Video exceeds replay size limit")
                sink.write(chunk)


def stills(clip):
    with TemporaryDirectory() as folder:
        video = Path(folder) / "clip.mp4"
        download_clip(clip, video)
        frames = []
        for fraction in (0.15, 0.50, 0.85):
            at = clip.seconds * fraction
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-protocol_whitelist",
                    "file,pipe",
                    "-ss",
                    f"{at:.3f}",
                    "-threads",
                    "1",
                    "-f",
                    "mov",
                    "-i",
                    str(video),
                    "-map",
                    "0:v:0",
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=512:512:force_original_aspect_ratio=decrease",
                    "-an",
                    "-c:v",
                    "mjpeg",
                    "-f",
                    "image2pipe",
                    "pipe:1",
                ],
                capture_output=True,
                check=True,
                timeout=12,
            )
            if not result.stdout.startswith(b"\xff\xd8"):
                raise ValueError("Missing video frame")
            url = "data:image/jpeg;base64," + base64.b64encode(result.stdout).decode(
                "ascii"
            )
            frames.append(
                (
                    f"{clip.role}, sampled video still near {at:.1f}s. No audio; intervals omitted.",
                    url,
                )
            )
        return tuple(frames)


def visible_clips(eligible, pages, *, test_mode=True):
    matches = {}
    cursor = None
    for _ in range(pages):
        raw = _fetch_posts_eligible_for_notes(100, test_mode, cursor)
        includes = raw.get("includes") or {}
        media = {m["media_key"]: m for m in includes.get("media", [])}
        refs = {r["id"]: r for r in includes.get("tweets", [])}
        clips = {
            p["id"]: c
            for p in raw.get("data", [])
            if p["id"] in eligible and (c := first_clip(p, refs, media))
        }
        for item in _parse_posts_eligible_response(raw):
            pid = item.post.post_id
            if pid in clips:
                matches[pid] = (item, clips[pid])
        cursor = (raw.get("meta") or {}).get("next_token")
        if not cursor:
            break
    return matches


def replay(args):
    mode = "public" if args.public else "test"
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        eligible = {
            p
            for (p,) in db.execute(
                """SELECT post FROM work WHERE mode=? AND retry_at IS NULL
               EXCEPT SELECT post FROM submissions WHERE mode=?""",
                (mode + "/" + args.model, mode),
            )
        }
        trial = rsi.latest_trial(db, args.model, mode)
        if not trial:
            raise ValueError(f"No {mode} experiment for this model")
        generation = trial.generation
    policy = trial.serving_policy
    if args.only_post:
        eligible.intersection_update(args.only_post)
    matches = visible_clips(eligible, args.pages, test_mode=not args.public)
    if args.public:
        now = time.time()
        matches = {
            p: v
            for p, v in matches.items()
            if 0 <= now - v[0].post.created_at.timestamp() < 8 * 3600
        }
        policy = policies_for(policy)["image_plan"]
    chosen = sorted(
        matches, key=lambda p: sha256((args.seed + "/" + p).encode()).digest()
    )[: args.posts]
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.touch(mode=0o600, exist_ok=False)
    record(
        args.log,
        event="video_replay_started",
        eligible=len(matches),
        selected=len(chosen),
        model=args.model,
        mode=mode,
        requested=args.only_post,
    )

    def compare(pid):
        item, clip = matches[pid]
        poster = (
            (f"{clip.role}, video preview only; no audio or motion.", clip.poster),
        )
        try:
            frames = stills(clip)
        except (
            OSError,
            ValueError,
            requests.RequestException,
            subprocess.SubprocessError,
        ) as exc:
            record(
                args.log,
                event="video_replay_unavailable",
                post_id=pid,
                error=type(exc).__name__,
            )
            return "error", "error"
        arms = [("poster", poster), ("frames", poster + frames)]
        if sha256(pid.encode()).digest()[0] % 2:
            arms.reverse()
        drafts = {
            arm: assess(item, args.log, policy, image_inputs=images, mode=mode)
            for arm, images in arms
        }
        outcomes = {arm: d.outcome for arm, d in drafts.items()}
        if args.public:
            record(
                args.log,
                event="public_video_drafts",
                post_id=pid,
                clip_role=clip.role,
                clip_seconds=clip.seconds,
                arms={
                    arm: {
                        "outcome": d.outcome,
                        "score": d.score,
                        "text": d.note.note_text if d.note else None,
                        "cites_search_result": source_evidence(d)[1],
                        "all_citations_opened": d.all_citations_opened,
                    }
                    for arm, d in drafts.items()
                },
            )
        record(args.log, event="video_pair", post_id=pid, **outcomes)
        return outcomes["poster"], outcomes["frames"]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(compare, chosen))
    record(
        args.log,
        event="public_video_result" if args.public else "design_replay_result",
        parent_generation=generation,
        dimension="sampled_video_frames",
        sample=f"Completed, unsubmitted {mode} posts with an X-hosted MP4 of 3–180s and a poster.",
        candidate_policy="Add three labeled video stills to the same poster for research and independent verification.",
        selected=len(chosen),
        **rsi.tally(results),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--public",
        action="store_true",
        help="Test current formal arrivals under eight hours with the image search policy",
    )
    parser.add_argument("--only-post", action="append", default=[])
    parser.add_argument(
        "--posts", type=int, choices=range(1, 101), default=12, metavar="1..100"
    )
    parser.add_argument(
        "--workers", type=int, choices=range(1, 9), default=4, metavar="1..8"
    )
    parser.add_argument("--pages", type=int, default=12)
    parser.add_argument("--seed", default="video-frames-v1")
    args = parser.parse_args()
    dotenv.load_dotenv()
    os.umask(0o077)
    os.environ["NOTE_MODEL_NAME"] = args.model
    replay(args)
