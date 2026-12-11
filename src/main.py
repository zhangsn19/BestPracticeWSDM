import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import List

import dotenv

import public_source_review
from cnapi.get_api_eligible_posts import get_posts_eligible_for_notes
from cnapi.submit_note import submit_note
from cnapi.xurl_util import check_xurl_ready
from data_models import NoteResult, PostWithContext
from note_writer.llm_util import model_api_key
from note_writer.write_note import research_post_and_write_note


def _xurl_error_details(exc: Exception) -> str:
    """xurl prints the X API's error response to stdout; surface it instead of a bare exit code."""
    if isinstance(exc, subprocess.CalledProcessError):
        return ((exc.stdout or "") + (exc.stderr or "")).strip() or str(exc)
    return str(exc)


def _check_setup() -> None:
    """Fail early, with a clear message, on the most common setup problems."""
    if not model_api_key():
        sys.exit("No model API key configured. See .env.example.")
    xurl_problem = check_xurl_ready()
    if xurl_problem:
        sys.exit(xurl_problem)


def _worker(
    post_with_context: PostWithContext,
    dry_run: bool = False,
    test_mode: bool = True,
):
    """
    Fetch and try to write and submit a note for one post.
    If `dry_run` is True, do not submit notes to the API, just print them to the console.
    """
    note_result: NoteResult = research_post_and_write_note(post_with_context)

    log_strings: List[str] = ["-" * 20, f"Post: {post_with_context.post.post_id}", "-" * 20]
    if note_result.context_description is not None:
        log_strings.append(
            f"\n*POST TEXT AND ANY QUOTED OR REPLIED-TO POST:*\n{note_result.context_description}\n"
        )
    if note_result.error is not None:
        log_strings.append(f"\n*ERROR:* {note_result.error}")
    if note_result.refusal:
        log_strings.append(f"\n*REFUSAL:* {note_result.refusal}")
    if note_result.note:
        log_strings.append(f"\n*NOTE:*\n  {note_result.note.note_text}\n")
        log_strings.append(
            f"\n*MISLEADING TAGS:*\n  {[tag.value for tag in note_result.note.misleading_tags]}\n"
        )

    if note_result.note is not None and not dry_run and not test_mode:
        audit = {}
        try:
            verdict = public_source_review.review_for_public_send(
                note_result.note, (), audit, expected_post=post_with_context.post.post_id
            )
        except Exception as exc:  # noqa: BLE001 -- any review failure must withhold this draft
            verdict = "retry"
            audit["error"] = type(exc).__name__
        if verdict != "approved":
            log_strings.append(f"\nPublic review: {verdict} ({audit.get('reason') or audit.get('error') or audit.get('relation')})\n")
            print("".join(log_strings))
            return

    if note_result.note is not None and not dry_run:
        try:
            response = submit_note(
                note=note_result.note,
                test_mode=test_mode,
                verbose_if_failed=False,
            )
            note_id = response["data"]["id"]
            log_strings.append(f"\n*SUCCESSFULLY SUBMITTED NOTE*\nNote ID: {note_id}\n")
        except Exception as e:
            log_strings.append(
                "\n*ERROR SUBMITTING NOTE* (if it says a note already exists, we already wrote a note "
                f"on this post; moving on):\n{_xurl_error_details(e)}\n"
            )
    print("".join(log_strings) + "\n")


def main(
    num_posts: int = 10,
    dry_run: bool = False,
    concurrency: int = 1,
    test_mode: bool = True,
):
    """
    Get up to `num_posts` recent posts eligible for notes and write notes for them.
    If `dry_run` is True, do not submit notes to the API, just print them to the console.
    """

    print(f"Getting up to {num_posts} recent posts eligible for notes (test_mode={test_mode})")
    try:
        eligible_posts: List[PostWithContext] = get_posts_eligible_for_notes(
            max_results=num_posts, test_mode=test_mode
        )
    except subprocess.CalledProcessError as e:
        sys.exit(
            "Could not fetch posts eligible for notes. The X API said:\n"
            f"{_xurl_error_details(e)}\n\n"
            "Check that xurl is logged in with OAuth 2.0 (`xurl auth status`, README step A.1), that your account is "
            "enrolled as an AI Note Writer (README step 2.2), and that your app has Read and write "
            "permissions (README step 2.1)."
        )
    print(f"Found {len(eligible_posts)} recent posts eligible for notes")
    print(
        f"  Eligible Post IDs: {', '.join([str(post_with_context.post.post_id) for post_with_context in eligible_posts])}\n"
    )
    if len(eligible_posts) == 0:
        print("No posts to process.")
        return

    if concurrency > 1:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [
                executor.submit(_worker, post, dry_run, test_mode) for post in eligible_posts
            ]
            for future in futures:
                future.result()
    else:
        for post in eligible_posts:
            _worker(post, dry_run, test_mode)
    print("Done.")


if __name__ == "__main__":
    dotenv.load_dotenv()
    parser = argparse.ArgumentParser(description="Run note‑writing bot once.")
    parser.add_argument(
        "--num-posts", type=int, default=10, help="Number of posts to process"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not submit notes to the API, just print them to the console",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of concurrent tasks to run",
    )
    args = parser.parse_args()
    _check_setup()
    main(
        num_posts=args.num_posts,
        dry_run=args.dry_run,
        concurrency=args.concurrency,
        test_mode=os.getenv("TEST_MODE", "true").strip().lower() != "false",
    )
