# inspect-ai skill for Claude Code

A Claude Code skill for writing, debugging, and understanding [Inspect AI](https://inspect.aisi.org.uk/) evaluations — the LLM eval framework by the UK AI Security Institute.

The skill bundles deep reference material (API, architecture, patterns, examples) drawn from production evals used by Anthropic, Apollo Research, METR, Redwood Research, and the `inspect_evals` repo.

## What it does

Invoke it with `/inspect-ai <what you want to build or ask>` and Claude will help you:

- Write tasks, solvers, scorers, datasets, agents, and tools
- Debug failing evals
- Understand the framework's architecture and conventions
- Follow patterns from real-world evals

## Install

Clone this repo into your Claude Code skills directory:

```bash
git clone https://github.com/husayni/inspect-ai-skill.git ~/.claude/skills/inspect-ai
```

That's it — Claude Code picks up skills in `~/.claude/skills/` automatically. Restart your session and `/inspect-ai` will be available.

To update later:

```bash
cd ~/.claude/skills/inspect-ai && git pull
```

To uninstall:

```bash
rm -rf ~/.claude/skills/inspect-ai
```

## Contents

- `SKILL.md` — skill entrypoint and core guidance
- `api-reference.md` — API surface reference
- `architecture.md` — framework architecture
- `patterns.md` — idiomatic patterns
- `examples.md` — worked examples

## License

MIT
