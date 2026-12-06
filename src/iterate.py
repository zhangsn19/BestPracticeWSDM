"""Read-only qualification runs with a durable record of each decision."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import dotenv

from cnapi.get_api_eligible_posts import get_eligible_page, get_posts_eligible_for_notes
from cnapi.legacy_auth import ENV_KEYS
from cnapi.xurl_util import check_xurl_ready, run_xurl
from data_models import ProposedMisleadingNote
from note_writer.llm_util import model_api_key
from note_writer.write_note import research_post_and_write_note


def record(path, **event):
    event["at"] = datetime.now(timezone.utc).isoformat()
    line = json.dumps(event, ensure_ascii=False)
    with path.open("a") as output:
        output.write(line + "\n")
    print(line, flush=True)


def evaluate(log, note):
    payload = json.dumps({"post_id": note.post_id, "note_text": note.note_text})
    try:
        response = run_xurl(["xurl", "-X", "POST", "/2/notes/evaluate", "-d", payload])
        score = response["data"]["claim_opinion_score"]
    except Exception as exc:
        record(log, event="evaluation_error", post_id=note.post_id, reason=str(exc))
        return None
    else:
        record(log, event="evaluation", post_id=note.post_id, claim_opinion_score=score)
        return score


def revise_previous(args):
    args.log.parent.mkdir(parents=True, exist_ok=True)
    events = [json.loads(line) for path in args.revise_from for line in path.read_text().splitlines()]
    originals = {}
    for event in events:
        if event["event"] == "decision" and event.get("draft"):
            originals[event["post_id"]] = event["draft"]
    rejected_ids = {
        event["post_id"] for event in events
        if event["event"] == "evaluation" and event["claim_opinion_score"] <= 0
    }
    posts = get_posts_eligible_for_notes(args.posts, test_mode=True)
    os.environ["NOTE_MODEL_NAME"] = args.models.split(",")[0]
    for post in posts:
        post_id = post.post.post_id
        if post_id not in rejected_ids or post_id not in originals:
            continue
        original = ProposedMisleadingNote(post_id=post_id, note_text=originals[post_id], misleading_tags=[])
        result = research_post_and_write_note(post, rejected=original)
        record(
            args.log, event="revision", post_id=post_id,
            draft=result.note.note_text if result.note else result.draft,
            outcome="model_pass" if result.note else result.refusal or result.error,
        )
        if result.note and result.note.note_text != original.note_text:
            score = evaluate(args.log, result.note)
            if score is not None and score > 0:
                record(args.log, event="target_reached", post_id=post_id)
                return 0
    return 1


def run(args):
    args.log.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    models = args.models.split(",")
    pagination_token = None
    for round_index in range(args.rounds):
        model = models[round_index % len(models)]
        os.environ["NOTE_MODEL_NAME"] = model
        record(args.log, event="round", model=model, round=round_index + 1)
        try:
            posts, pagination_token = get_eligible_page(args.posts, pagination_token)
        except Exception as exc:
            record(args.log, event="feed_error", reason=str(exc))
            time.sleep(args.pause)
            continue
        candidates = [post for post in posts if (model, post.post.post_id) not in seen]
        record(args.log, event="candidates", post_ids=[post.post.post_id for post in candidates])
        passed = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(research_post_and_write_note, post): post for post in candidates}
            for completed in as_completed(jobs):
                post = jobs[completed]
                result = completed.result()
                seen.add((model, post.post.post_id))
                record(
                    args.log,
                    event="decision",
                    model=model,
                    post_id=post.post.post_id,
                    draft=result.note.note_text if result.note else result.draft,
                    outcome="model_pass" if result.note else result.refusal or result.error,
                )
                if result.note is None:
                    continue
                if args.evaluate:
                    score = evaluate(args.log, result.note)
                    if score is None:
                        continue
                    if score <= 0 and not passed:
                        original = result.note
                        revised = research_post_and_write_note(post, rejected=original)
                        record(
                            args.log, event="revision", post_id=original.post_id,
                            draft=revised.note.note_text if revised.note else revised.draft,
                            outcome="model_pass" if revised.note else revised.refusal or revised.error,
                        )
                        if revised.note is None or revised.note.note_text == original.note_text:
                            continue
                        result = revised
                        score = evaluate(args.log, result.note)
                    if score is None or score <= 0:
                        continue
                passed.append(result.note)
                if len(passed) == 1:
                    record(args.log, event="target_reached", post_id=result.note.post_id)
        if passed:
            return 0
        if round_index + 1 < args.rounds:
            time.sleep(args.pause)
    record(args.log, event="round_budget_exhausted")
    return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--credential-stdin", action="store_true")
    parser.add_argument("--evaluate", action="store_true", help="Get an X score without publishing")
    parser.add_argument("--revise-from", type=Path, nargs="+")
    parser.add_argument("--log", type=Path, default=Path(".run/quality.jsonl"))
    parser.add_argument("--models", default="grok-4.1,grok-4")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--posts", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pause", type=int, default=10)
    options = parser.parse_args()
    dotenv.load_dotenv()
    if options.credential_stdin:
        os.environ.update(zip((*ENV_KEYS, "NOTE_MODEL_API_KEY"), json.loads(sys.stdin.readline()), strict=True))
        os.environ["X_AUTH_MODE"] = "oauth1"
    if not model_api_key():
        sys.exit("No model API key configured")
    problem = check_xurl_ready()
    if problem:
        sys.exit(problem)
    sys.exit(revise_previous(options) if options.revise_from else run(options))
