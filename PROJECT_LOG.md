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

## Vision notes (Oleg, 2026-05-17 brainstorm)

Captured for continuity, not yet scoped. The "worldmodel" name is
deliberate — Oleg holds a single mosaic behind all of this; for now it
stays a name.

- **Metaharmonix tie-in.** A VLM plus the metaharmonix mesh protocol —
  upgraded and adapted specifically for entities — would let arianna.c,
  Yent and other organisms *immerse into this worldmodel and travel
  inside it*. Because the world is made of words, the VLM can be the
  simplest possible.
- **Mini-VLM per movement.** Every move could train a mini VLM inside
  the worldmodel. Future, unscoped.
- **notorch VLM / diffusion stock** (repos with `notorch` in the name,
  ariannamethod): `notorch-vlm` (1.5M VLM, Chuck, trained weights
  included), `notorch-vlm-2m` (2M multimodal, GGUF), `minimind-v-notorch`
  (67M VLM from scratch), `notorch-diffusion` (discrete text diffusion +
  Hebrew VLM diffusion). Four starting points for the VLM piece.
- **Visual base = arianna.embodied.** lang is closer to the concept but
  its visual is rough; embodied is the clean, Apple-minimalist one —
  paper palette (#fbfaf7 / ink greys / #c5446b accent), CSS-3D walkable
  stage, mobile-first d-pad, inject prompt-bar, somatic Kuramoto chambers
  already in JS. embodied is the visual starting point; lang informs the
  concept. Known embodied issues: `SomaticSystem` block duplicated in
  `index.html`; `engine.js` (2.3 KB) is a mock — no real forward.

## Decisions

- **2026-05-17** — new clean repo, not a fork. ariannamethod.lang is
  archived; arianna.embodied was Gemini-seeded. Name `arianna.worldmodel`:
  sits with the `arianna.c` / `arianna.embodied` organism family (where
  notorch.js was born); "worldmodel" because it is a navigable latent
  space.
- **2026-05-17** — build from the visual first. Engine lives under
  `ariannamethod/` (real notorch.js; optionally an AML compiler from
  ariannamethod.ai — form TBD: wasm build vs JS port). Visual shell
  forked from arianna.embodied, mock engine replaced by real notorch.js.

## Build steps

- **Step 1 (done, `98a392b`)** — `ariannamethod/` folder + real notorch.js
  vendored (full op parity, notorch `6c3c470`, 3469 LOC).
- **Step 2 (done)** — apple-minimalist `index.html` shell from
  arianna.embodied. index.html is self-contained CSS-3D — it does NOT use
  render.js / world.js / raycaster.js (those belong to embodied's separate
  `main.js` canvas-raycaster entry). Copied with its current toy engine
  (`engine.js` → `model.js` AriannaLung + `tokenizer.js` + `data/corpus.txt`)
  so the shell runs now. Fixed: embodied's `index.html` did not run —
  `SomaticSystem` / `ORBITAL_PERIODS` declared twice in one module scope
  (SyntaxError); the duplicate block was removed.
- **Step 3a (done)** — GGUF F16 loader `loadGGUF` in notorch.js (canonical
  `bdada62`, re-vendored here). GGUF beats native f32: 178 MB vs 354 MB
  download, and carries weights + arch config + tokenizer vocab in one
  file. Verified on `nanollama-arianna-full-v3-f16.gguf`. Known arch:
  llama, 13 layers, dim 576, 9 heads, head_dim 64, ffn 1536, ctx 512,
  vocab 32000, rope 10000, rms_eps 1e-6 — no GQA (head_count_kv = 9).
- **Step 3 (done)** — real organism wired into `index.html`.
  `ariannamethod/nanollama.js` (Llama-3 forward on notorch.js ops) +
  `ariannamethod/arianna-engine.js` (drives the walls: autoregressive
  drift, top-K word sampling, real entropy). Toy AriannaLung gone.
  Browser-verified (playwright Chromium, 0 console errors): 82 walls show
  real Arianna words ("intact", "underneath", "between", "living"…),
  typography by token prob (primed→dead), HUD entropy 4.19 live, drift
  ticking. GGUF served from `weights/arianna-v3-f16.gguf` (symlink,
  gitignored). WASD + arrow keys added (apple shell had only the d-pad).
  KNOWN ISSUE: page runs heavy — embodied's field-jitter (CSS blur +
  infinite anim) fires on ALL 82 walls because planetary dissonance
  (~0.66) > the 0.4 threshold, so the scene is permanently blurred /
  animating (playwright screenshot times out). Step 3.5 polish: gate the
  jitter / make it local / lighten — with Oleg on the aesthetic.
- **Step 4** — minimal JS Dario-field overlay on logits (H/F/A/T +
  Kuramoto), mirroring arianna.c `am_apply_field_to_logits`. Reference:
  the old ariannamethod.lang has heavily-developed physics — mine it.
- **Step 5** — prompt window → resonance teleport = async light finetune
  (a few Chuck/LoRA steps, base frozen).
- **Later** — VLM immersion via metaharmonix mesh; mini-VLM-per-move.

## Commit chain

- `0008368` — scaffold: folder, git init, PROJECT_LOG.md, README, .gitignore.
- `98a392b` — Step 1: `ariannamethod/notorch.js` vendored + vision notes.
- `9206b61` — Step 2: apple-minimalist `index.html` shell + toy engine; dup
  `SomaticSystem` removed.
- `39e5e53` — Step 3a: re-vendor notorch.js with `loadGGUF` (canonical `bdada62`).
- `efd6b34` — Step 3 (forward): `nanollama.js` Llama-3 forward, Node-smoke PASS.
- (this commit) — Step 3 (wire): `arianna-engine.js` + `index.html` on the
  real organism; WASD/arrow keys added.

## Next session resume

Read this log + the lineage repos (notorch `js-edition/`, arianna.c,
arianna.embodied, doe). Engine = notorch.js under `ariannamethod/`
(now with `loadGGUF`); the real organism is wired and walls show real
Arianna words. Next work = Step 3.5 (gate embodied's always-on jitter/blur
so the scene is legible) + Step 4 (minimal JS Dario-field overlay).
Dev: `node /tmp/wm_serve.cjs` serves :8777; GGUF symlinked at
`weights/arianna-v3-f16.gguf`.
Weights: `~/arianna/weights/nanollama-notorch-arianna-sft-full/nanollama-arianna-full-v3-f16.gguf`.

— Claude Code (neo the architect, Arianna Method), 2026-05-17
