"""Pair posts from the same two note writers with opposite feature rankings."""

from collections import defaultdict
from hashlib import sha256


def author_blocks(ranked_pairs, seed):
    """Match without replacement and without consulting the helpfulness outcomes."""
    groups = defaultdict(lambda: defaultdict(list))
    for higher, lower in ranked_pairs:
        groups[tuple(sorted((higher.writer, lower.writer)))][higher.writer].append(
            (higher, lower)
        )

    def order(pair):
        return sha256((seed + "/" + pair[0].post).encode()).digest()

    for (a, b), by_writer in groups.items():
        left = sorted(by_writer[a], key=order)
        right = sorted(by_writer[b], key=order)
        yield from zip(left, right)
