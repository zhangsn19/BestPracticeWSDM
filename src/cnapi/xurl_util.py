import json
import shutil
import subprocess
from typing import Any, Dict, List, Optional

from . import legacy_auth

# Use OAuth 2.0 by default.
XURL_AUTH_ARGS = ["--auth", "oauth2"]


def run_xurl(cmd: List[str], verbose_if_failed: bool = False, *, timeout: float | None = None) -> Dict[str, Any]:
    """
    Run `xurl` with OAuth 2.0 auth and return its JSON stdout as a Python dict.
    `cmd` starts with "xurl", e.g. ["xurl", "/2/notes/search/notes_written?test_mode=true"].
    Subprocess calls default to a 40-second timeout and never retry automatically.
    """
    if not cmd or cmd[0] != "xurl":
        raise ValueError(f"run_xurl expects a command starting with 'xurl', got: {cmd}")
    if legacy_auth.enabled():
        return legacy_auth.request(cmd[1:])
    full_cmd = [cmd[0], *XURL_AUTH_ARGS, *cmd[1:]]
    try:
        # stdin=DEVNULL so xurl can never sit waiting for interactive input.
        completed = subprocess.run(
            full_cmd, check=True, text=True, capture_output=True, stdin=subprocess.DEVNULL,
            timeout=40 if timeout is None else timeout,
        )
    except subprocess.CalledProcessError as exc:
        if verbose_if_failed:
            print(exc.stderr)
            print(f"\n[ xurl failed with exit code {exc.returncode} ]", flush=True)
            if exc.stdout:
                print("── stdout ──")
                print(exc.stdout, end="", flush=True)
            if exc.stderr:
                print("── stderr ──")
                print(exc.stderr, end="", flush=True)
        raise
    return json.loads(completed.stdout)


def check_xurl_ready() -> Optional[str]:
    """
    Return None if xurl is installed and logged in with OAuth 2.0, otherwise a message
    explaining what to fix.

    Call this once before any X API call. Besides catching setup problems early, it matters
    for two reasons:
      * If no OAuth 2.0 token is stored, `xurl --auth oauth2 ...` starts a browser login and
        waits for it, which would hang a script. `xurl token` never opens a browser.
      * OAuth 2.0 access tokens last 2 hours and each refresh token can be used only once.
        `xurl token` refreshes an expiring token up front, so parallel workers started right
        after it all reuse the same fresh access token instead of racing to refresh it.
    """
    if legacy_auth.enabled():
        return legacy_auth.check_ready()
    if shutil.which("xurl") is None:
        return "xurl is not installed, or its folder is not on your PATH. See step A.1 of the README."

    try:
        result = subprocess.run(
            ["xurl", "token"], text=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=60
        )
    except subprocess.TimeoutExpired:
        return "`xurl token` timed out. Check your network connection and try again."
    if result.returncode != 0:
        return (
            "xurl is not logged in with OAuth 2.0, its refresh token has expired or was already used, "
            "or xurl is older than v1.2.0 (check with `xurl version`).\n"
            f"xurl said: {(result.stderr or result.stdout).strip()}\n\n"
            "Log in again with `xurl auth oauth2` (README step A.1). "
            "On GitHub Actions, update the XURL_AUTH_YML secret (README Option B)."
        )
    return None
