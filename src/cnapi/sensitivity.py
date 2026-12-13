"""Honor X's author- or platform-supplied flag on writer inputs."""

import os


def skip_sensitive(post):
    return post.get("possibly_sensitive") is True and os.getenv("NOTE_WRITER_SKIP_SENSITIVE", "1") != "0"
