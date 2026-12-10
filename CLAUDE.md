# Virtual CFO project notes

- Entry point: `python run_cfo.py` (all agents) or `--stage <name>` for one agent. Package: `vcfo/`.
- Agents live in `vcfo/agents/` and subclass `Agent` (`analyze` -> `verify` -> `render`/`write`). `verify`
  returns `Check`s; a failed critical check raises `HandoffValidationError` and stops the pipeline.
- Hand-offs between agents are the JSON files in `output/data/<agent key>.json`.
- Rule: **all financial arithmetic stays in Python.** Claude subagents (`.claude/agents/`) run stages and
  explain the results; they must never compute or edit figures.
- Classification keywords: `vcfo/classification.py` (first matching rule wins, order matters).
