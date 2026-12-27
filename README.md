# `helios-infer`

Minimal, zero-C-dependency local LLM inference engine workspace (isolated from `sourcelang`).

- Master specification: [`SPEC.md`](SPEC.md)
- Phase specs: [`specs/`](specs/)
- DeepSeek worker prompts: [`prompts/`](prompts/)
- State tracker: [`.lab-state/CURRENT_STATE.md`](.lab-state/CURRENT_STATE.md)

## Workflow

Each phase runs in its own isolated git worktree (`../helios-infer-phaseN`) on branch `feat/phaseN-*`. Workers never commit or push; the architect audits diffs against the allowlist, verifies exit gates, and merges into `main`.
