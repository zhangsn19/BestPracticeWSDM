"""Offline fit from the monthly archive. Export aggregate coefficients only."""

import argparse
import json
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

import post_prior
from post_cohorts import prose
from study_post_cohorts import DAY, day_ms, sample


def split(rows, boundary):
    # Allow 24h for a Note and 72h for its first helpful status before the next period.
    seen = set()
    train, test = [], []
    for at, text, helpful, total, *_ in sorted(rows):
        key = prose(text).casefold()
        if key in seen:
            continue
        seen.add(key)
        if at < boundary:
            train.append((text, helpful, total))
        elif at >= boundary + 4 * DAY:
            test.append((text, helpful, total))
    return train, test


def observations(rows):
    for text, helpful, total in rows:
        for index in range(total):
            yield text, int(index < helpful)


def fit_model(train, test):
    texts, labels = zip(*observations(train), strict=True)
    vectors = [post_prior.features(text) for text in texts]
    model = LogisticRegression(max_iter=1000).fit([list(row.values()) for row in vectors], labels)
    fit = {
        "active": True,
        "target": "first_non_nmr_helpful_within_72h",
        "train_posts": len(train), "train_notes": len(labels), "train_helpful": sum(labels),
        "baseline": sum(labels) / len(labels),
        "weights": dict(zip(vectors[0], model.coef_[0].tolist(), strict=True)),
        "intercept": float(model.intercept_[0]),
    }
    holdout, actual = zip(*observations(test), strict=True)
    scores = [post_prior.estimate(t, fit) for t in holdout]
    baseline = [fit["baseline"]] * len(actual)
    metrics = {
        "posts": len(test), "notes": len(actual), "helpful": sum(actual),
        "auc": float(roc_auc_score(actual, scores)),
        "log_loss": float(log_loss(actual, scores)), "base_log_loss": float(log_loss(actual, baseline)),
        "brier": float(brier_score_loss(actual, scores)), "base_brier": float(brier_score_loss(actual, baseline)),
    }
    fit["validation"] = metrics
    fit["active"] = (metrics["auc"] > .5 and metrics["log_loss"] < metrics["base_log_loss"]
                     and metrics["brier"] < metrics["base_brier"])
    return fit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--train-before", required=True)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = sample(args.archive, day_ms(args.as_of))
    fit = fit_model(*split(rows, day_ms(args.train_before)))
    fit.update(train_before=args.train_before, as_of=args.as_of)
    args.output.write_text(json.dumps(fit, indent=2) + "\n", encoding="utf8")
