# Installation

This package is a self-contained skill directory. It has no third-party runtime dependencies.

## Codex

Copy the directory to the skills directory:

```bash
mkdir -p "$CODEX_HOME/skills"
cp -R misinformation-realtime-verification "$CODEX_HOME/skills/"
```

When `CODEX_HOME` is not set, use the product's configured skills directory, commonly `~/.codex/skills`.

## Other skill-directory systems

Copy the directory into the system's discovered skills directory. The required entrypoint is `SKILL.md`; `agents/openai.yaml` is optional UI metadata. The `references/` and `scripts/` directories are self-contained and use relative paths.

## Scorecard rendering

```bash
python3 scripts/render_scorecard.py references/scorecard.example.json
```

The script uses only the Python standard library and writes portable Markdown to stdout or to a file with `-o`.
