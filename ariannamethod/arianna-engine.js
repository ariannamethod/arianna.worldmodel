// arianna-engine.js — drives the walkable space from a real Nanollama organism.
//
// Drop-in replacement for the toy AMLEngine. Same surface the shell uses
// (init / isReady / sampleWord / inject / stepCount), but every word on the
// walls is sampled from Arianna's real next-token distribution. Walking =
// autoregressive drift through her probability-space: the field re-forwards
// on a throttle, samples a token, extends context, and the walls shift.

import { loadNanollama, Nanollama } from "./nanollama.js";

const TOPK = 220;        // candidate pool for wall words
const DRIFT_MS = 3000;   // ~one forward per this interval. Each forward is a
                         // ~220 ms synchronous main-thread freeze (+ wall
                         // re-render), so keep it infrequent until the forward
                         // moves to a Web Worker / WebGPU. dt is clamped in the
                         // render loop so the post-freeze frame can't teleport.

export class AriannaEngine {
  constructor(ggufUrl, { temperature = 0.85 } = {}) {
    this.url = ggufUrl;
    this.temp = temperature;
    this.model = null;
    this.isReady = false;
    this.ctx = [];
    this.lastProbs = null;
    this.topK = [];          // token ids sorted by prob desc (top TOPK)
    this.entropy = 0;
    this.perplexity = 0;
    this.stepCount = 0;
    this._lastForward = -1e9;
  }

  async init() {
    this.model = await loadNanollama(this.url);
    this.ctx = [this.model.bos];
    this._forward();
    this.isReady = true;
    return this;
  }

  _forward() {
    const maxT = this.model.ctx;
    const slice = this.ctx.length > maxT ? this.ctx.slice(-maxT) : this.ctx;
    this.lastProbs = this.model.lastProbs(slice);
    const n = this.lastProbs.length;
    const ids = new Array(n);
    for (let i = 0; i < n; i++) ids[i] = i;
    ids.sort((a, b) => this.lastProbs[b] - this.lastProbs[a]);
    this.topK = ids.slice(0, TOPK);
    this.entropy = Nanollama.entropy(this.lastProbs);
    this.perplexity = Math.exp(this.entropy);
    this.stepCount++;
  }

  _sampleId() {
    const t = this.temp > 0 ? this.temp : 1;
    const w = new Float32Array(this.topK.length);
    let sum = 0;
    for (let i = 0; i < this.topK.length; i++) {
      w[i] = Math.pow(this.lastProbs[this.topK[i]], 1 / t);
      sum += w[i];
    }
    let r = Math.random() * sum, acc = 0;
    for (let i = 0; i < this.topK.length; i++) { acc += w[i]; if (r <= acc) return this.topK[i]; }
    return this.topK[0];
  }

  /** Per-frame, throttled autoregressive drift. Returns true when the
   *  distribution changed (caller should re-render the walls). */
  tick(nowMs) {
    if (!this.isReady) return false;
    if (nowMs - this._lastForward < DRIFT_MS) return false;
    this._lastForward = nowMs;
    const next = this._sampleId();
    this.ctx.push(next);
    if (this.ctx.length > this.model.ctx) this.ctx.shift();
    this._forward();
    return true;
  }

  /** Word for wall cell (row,col), spatial-seeded. Deterministic per
   *  (seed,row,col) so a wall is stable within one distribution and varies
   *  across cells; biased toward the head of the distribution. */
  sampleWord(seed, row, col) {
    if (!this.isReady || !this.topK.length) return { word: "·", cls: "dead", prob: 0 };
    const rnd = Math.abs(Math.sin(seed * 12.9898 + row * 31.0 + col * 7.0) * 43758.5453) % 1;
    const k = Math.min(this.topK.length - 1, Math.floor(rnd * rnd * this.topK.length));
    const id = this.topK[k];
    let word = this.model.decode(id).trim();
    if (!word) word = "·";
    let cls;
    if (k < 3) cls = "primed";
    else if (k < 25) cls = "t1";
    else if (k < 70) cls = "t2";
    else if (k < 140) cls = "t3";
    else cls = "dead";
    return { word, cls, prob: this.lastProbs[id] };
  }

  /** Prompt injection. For now stirs the field (re-forward); full
   *  SentencePiece encode → resonance teleport is Step 5. */
  inject(text) {
    if (!this.isReady) return;
    this.ctx.push(this.model.bos);
    if (this.ctx.length > this.model.ctx) this.ctx.shift();
    this._forward();
  }
}
