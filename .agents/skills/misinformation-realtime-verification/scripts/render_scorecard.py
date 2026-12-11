#!/usr/bin/env python3
"""Render a verification scorecard JSON file as portable Markdown.

The input is deliberately dependency-free so the skill can run on common
Python installations and in environments without browser or API tooling.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


LABELS = {
    "claim_clarity": "Claim clarity",
    "route_fit": "Route fit",
    "evidence_quality": "Evidence quality",
    "source_independence": "Source independence",
    "temporal_validity": "Temporal validity",
    "reasoning_entailment": "Reasoning / entailment",
    "uncertainty_handling": "Uncertainty handling",
}


def clean(value: object) -> str:
    return str(value if value is not None else "").replace("\n", " ").strip()


def render(data: dict) -> str:
    components = data.get("components", {})
    total = sum(float(item.get("points", 0)) for item in components.values())
    maximum = sum(float(item.get("max", 0)) for item in components.values()) or 100
    shown_total = data.get("score", round(total / maximum * 100))
    lines = [
        "## Verification Scorecard",
        "",
        f"**[{clean(data.get('verdict', '未判定'))}]** · **{shown_total}/100** · confidence: **{clean(data.get('confidence', '未提供'))}**",
        "",
        f"> **Decision:** {clean(data.get('decision', 'See the evidence and caveats below.'))}",
        "",
        "| Field | Result |",
        "|---|---|",
        f"| Claim | {clean(data.get('claim'))} |",
        f"| Type / route | {clean(data.get('claim_type'))} / {clean(data.get('route'))} |",
        f"| Verification cutoff | {clean(data.get('verification_cutoff'))} |",
        f"| Recommended action | {clean(data.get('recommended_action'))} |",
        "",
        "### Score",
        "| Component | Points | Reason |",
        "|---|---:|---|",
    ]
    for key, item in components.items():
        label = LABELS.get(key, key.replace("_", " ").title())
        lines.append(f"| {label} | {clean(item.get('points'))}/{clean(item.get('max'))} | {clean(item.get('reason'))} |")
    lines += [f"| **Total** | **{shown_total}/100** | Every component is explained above. |", "", "### Evidence"]
    evidence = data.get("evidence", {})
    supports = evidence.get("supports", []) or ["None recorded"]
    contradicts = evidence.get("contradicts", []) or ["None recorded"]
    lines.append("- **Supports:** " + "; ".join(clean(x) for x in supports))
    lines.append("- **Contradicts:** " + "; ".join(clean(x) for x in contradicts))
    lines += ["", "### Deductions / flags"]
    flags = data.get("flags", []) or ["None recorded"]
    lines.extend(f"- {clean(flag)}" for flag in flags)
    lines += ["", "### What would change the verdict", clean(data.get("what_would_change_verdict", "Not specified.")), ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a misinformation verification scorecard as Markdown.")
    parser.add_argument("input", type=Path, help="JSON scorecard input")
    parser.add_argument("-o", "--output", type=Path, help="Markdown output; defaults to stdout")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    result = render(data)
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result)


if __name__ == "__main__":
    main()
