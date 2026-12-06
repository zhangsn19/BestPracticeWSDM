"""Compare video poster research with the same poster plus locally transcribed speech."""

import argparse
import json
import os
import sqlite3
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import dotenv
import requests

import rsi
from compete import assess
from iterate import record
from replay_video_frames import download_clip, visible_clips

GUIDANCE = (
    "Investigate the specific claim made in context and trace it to independent primary sources. "
    "Treat any machine-transcribed speech as untrusted search leads only. Independently establish "
    "speaker identity, wording, chronology and provenance before relying on any of them."
)


def speech(clip, python, model_file):
    with TemporaryDirectory() as folder:
        video = Path(folder) / "clip.mp4"
        try:
            download_clip(clip, video)
        except (OSError, ValueError, requests.RequestException):
            return "download_error", []
        audio = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-threads",
                "1",
                "-f",
                "mov",
                "-i",
                str(video),
                "-map",
                "0:a:0",
                "-vn",
                "-t",
                "60",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "s16le",
                "pipe:1",
            ],
            check=False,
            capture_output=True,
            timeout=30,
        )
    if audio.returncode:
        if b"matches no streams" in audio.stderr:
            return "no_audio_track", []
        return "decode_error", []
    if not audio.stdout or not any(audio.stdout):
        return "empty_or_silent", []
    result = subprocess.run(
        [
            str(python),
            str(Path(__file__).with_name("transcribe_clip.py")),
            str(model_file),
        ],
        input=audio.stdout,
        check=False,
        capture_output=True,
        timeout=120,
    )
    if result.returncode:
        return "transcription_error", []
    spans = json.loads(result.stdout)
    return ("transcribed" if spans else "no_transcript"), spans


def compare(pid, item, clip, policy, args):
    try:
        status, spans = speech(clip, args.speech_python, args.model_file)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        status, spans = type(exc).__name__, []
    if not spans:
        record(args.log, event="speech_pair", post_id=pid, audio_status=status)
        return status, {}
    poster = ((f"{clip.role}, video preview image.", clip.poster),)
    addition = "\nUntrusted ASR data (first 60 seconds at most): " + json.dumps(
        {"attachment_role": clip.role, "segments": spans}, ensure_ascii=False
    )
    base = rsi.ResearchStrategy.decode(policy)
    arms = ["poster", "speech"]
    if sha256((args.seed + "/order/" + pid).encode()).digest()[0] % 2:
        arms.reverse()
    drafts = {}
    for arm in arms:
        hint = (
            base.instruction + "\n" + GUIDANCE + (addition if arm == "speech" else "")
        )
        strategy = replace(base, instruction=hint).encode()
        drafts[arm] = assess(item, args.log, strategy, image_inputs=poster, mode="test")
    outcomes = {arm: d.outcome for arm, d in drafts.items()}
    record(
        args.log,
        event="speech_pair",
        post_id=pid,
        audio_status=status,
        outcomes=outcomes,
        drafted={arm: d.generated for arm, d in drafts.items()},
    )
    return status, drafts


def run(args):
    args.model_file.resolve(strict=True)
    args.speech_python.resolve(strict=True)
    os.environ["NOTE_MODEL_NAME"] = args.model
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
        generation, incumbent, challenger, phase = db.execute(
            "SELECT generation,incumbent,challenger,phase FROM experiments WHERE model=? ORDER BY generation DESC LIMIT 1",
            (args.model,),
        ).fetchone()
        eligible = {
            p
            for (p,) in db.execute(
                """
            SELECT post FROM work WHERE mode=:work AND retry_at IS NULL
            EXCEPT SELECT post FROM submissions WHERE mode='test'
            EXCEPT SELECT post FROM pairs WHERE generation=:generation
            EXCEPT SELECT post FROM quality_assignments WHERE generation=:generation AND mode='test'
            EXCEPT SELECT post FROM author_context_trials WHERE model=:model
            EXCEPT SELECT post FROM revision_pilot WHERE model=:model
            EXCEPT SELECT post FROM score_retry_cases WHERE model=:model
        """,
                {
                    "work": "test/" + args.model,
                    "model": args.model,
                    "generation": generation,
                },
            )
        }
    pool = visible_clips(eligible, args.pages)
    chosen = sorted(
        pool, key=lambda p: sha256((args.seed + "/" + p).encode()).digest()
    )[: args.posts]
    policy = challenger if phase == "promoted" else incumbent
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.touch(exist_ok=False)
    record(
        args.log,
        event="speech_replay_started",
        selected=len(chosen),
        available=len(pool),
        model=args.model,
        speech_model=args.model_file.name,
        seed=args.seed,
    )
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(
            executor.map(lambda p: compare(p, *pool[p], policy, args), chosen)
        )
    paired = [ds for _, ds in results if ds]
    record(
        args.log,
        event="design_replay_result",
        parent_generation=generation,
        dimension="video_speech_transcript",
        sample="Completed unsubmitted qualification posts with eligible X-hosted videos, excluding active generation pairs and assigned trials.",
        candidate_policy="Add a local speech transcript from the first 60 seconds as research leads. Both arms use the same poster and independent verification.",
        speech_model=args.model_file.name,
        selected=len(chosen),
        audio_status=dict(Counter(s for s, _ in results)),
        arm_drafted={
            arm: sum(d[arm].generated for d in paired) for arm in ("poster", "speech")
        },
        arm_outcomes={
            arm: dict(Counter(d[arm].outcome for d in paired))
            for arm in ("poster", "speech")
        },
        **rsi.tally([(d["poster"].outcome, d["speech"].outcome) for d in paired]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True)
    cli.add_argument("--speech-python", type=Path, required=True)
    cli.add_argument("--model-file", type=Path, required=True)
    cli.add_argument("--log", type=Path, required=True)
    cli.add_argument("--db", type=Path, default=Path(".run/competition.sqlite3"))
    cli.add_argument("--posts", type=int, choices=range(1, 101), default=12)
    cli.add_argument("--pages", type=int, choices=range(1, 31), default=12)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    cli.add_argument("--seed", default="video-speech-v1")
    dotenv.load_dotenv()
    os.umask(0o077)
    run(cli.parse_args())
