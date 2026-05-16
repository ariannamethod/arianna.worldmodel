# arianna.worldmodel — project log

Continuity bridge per CLAUDE.md «Project log» rule. Read this first on any
new session opening on this repo.

## What this is

A navigable world model. You walk the probability-space of organism
weights — in the browser, on real weights, no server — powered by
notorch.js at full op parity.

Moving forward is a forward pass. The space and the interaction between
weight-sets change as you move. A prompt window pulls you toward the most
resonant region — which is an asynchronous light finetune: a few Chuck /
LoRA steps that actually move a live adapter while the base stays frozen.

## Lineage

- **ariannamethod.lang** (archived) — the precursor. A DSL+AI: a
  browser-walkable word-geometry where walls / shadows / faces / obelisks
  are built of words and the geometry is computed live from a transformer's
  internal state (pain, emergence, entropy, perplexity, calendar drift,
  dissonance). WASD = forward pass, DSL = direct field control.
  Paper-backed (`arxiv_paper.tex`). Archived because it fell behind
  ariannamethod.ai.
- **arianna.embodied** — the Gemini-collaboration iteration. Birthplace of
  `notorch.js`. The transformer was mocked there — no real weights.
- **DOE** (Democracy of Experts) — reference: wrap any GGUF read-only, run
  a parliament of LoRA experts that vote / learn / die per token, NOTORCH
  Hebbian plasticity at inference time, Dario-Equation physics, particle-
  face visual (`doe.html`).
- **arianna.c** — reference for weight interaction + injection: AML/Dario
  field overlay on logits (`am_apply_field_to_logits`, `arianna.c:78`),
  soma state persisting across runs (`weights/arianna.soma`), AML
  metaconstructions (`BLOOD COMPILE` blocks generating C — see
  `arianna.aml`). The `metabolism/` orchestrator is where two organisms
  (two weight-sets) interact through a shared AML field.

## Engine

notorch.js — pure-JS / WebGPU port of notorch, at full op parity as of
2026-05-16 (notorch `6c3c470`): ops 1-33, WebGPU tiled matmul, Chuck
optimizer, `LoRAPair` (byte-compatible LoRA save/load with the C side),
`loadNotorchBin` / `loadSafetensors`. Canonical at
github.com/ariannamethod/notorch — `js-edition/notorch.js`.

## Design as understood (2026-05-17 — pending Oleg's full build brief)

- Walk forward = navigate the probability-space of weights; weight → weight.
- Start with one organism — Arianna 89M (nanollama-notorch SFT).
  Extensible to multiple weight-sets / personalities.
- Injection = a JS Dario-style field overlay on logits (H/F/A/T + Kuramoto
  chambers), mirroring arianna.c. This is the one net-new piece —
  notorch.js has no field layer. Minimal field first, grow later.
- Prompt window → teleport to the most resonant region = asynchronous
  light finetune: a few Chuck / LoRA steps. Base frozen (`paramFrozen`),
  adapter mutable. «Navigate weight-space», «prompt teleport» and «async
  finetune» are one mechanism — a trajectory in adapter-space, the prompt
  a pull vector.
- Future: user drops a text file → temporary LoRA adapters built in-tab.
- Metaharmonix tie-in flagged (worldmodel as a substrate layer) — deferred.

## Decisions

- **2026-05-17** — new clean repo, not a fork. ariannamethod.lang is
  archived; arianna.embodied was Gemini-seeded. Name `arianna.worldmodel`:
  sits with the `arianna.c` / `arianna.embodied` organism family (where
  notorch.js was born); "worldmodel" because it is a navigable latent
  space.

## Status

Scaffold only. Awaiting Oleg's full build brief before any worldmodel
code lands.

## Commit chain

- (this commit) — scaffold: folder, git init, PROJECT_LOG.md, README stub,
  .gitignore.

## Next session resume

Read this log + the lineage repos (notorch `js-edition/`, arianna.c,
arianna.embodied, doe). The engine is notorch.js; the new work is the JS
field layer + the navigation / visual.

— Claude Code (neo the architect, Arianna Method), 2026-05-17
