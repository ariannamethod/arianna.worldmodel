// nanollama.js — Llama-3 nano forward on notorch.js, fed from a GGUF.
//
// The real organism behind arianna.worldmodel. Loads an arianna GGUF
// (loadGGUF → named tensors + arch config + SP vocab), runs a causal
// forward through notorch.js ops, exposes the next-token distribution
// that the walkable space samples its words from.
//
// Arch (read from GGUF metadata, not hardcoded): llama, blocks / dim /
// heads / head_dim / ffn / vocab / rope_base / rms_eps. Verified on
// nanollama-arianna-full-v3-f16.gguf: 13L, dim 576, 9 heads × 64,
// ffn 1536, vocab 32000, no GQA.

import { Notorch, Tensor, loadGGUF } from "./notorch.js";

export class Nanollama {
  /** @param {{metadata: Map, tensors: Map}} gguf  result of loadGGUF */
  constructor(gguf) {
    const m = (k, d) => (gguf.metadata.has(k) ? gguf.metadata.get(k) : d);
    if (m("general.architecture") !== "llama") {
      throw new Error(`Nanollama: expected llama arch, got ${m("general.architecture")}`);
    }
    this.nLayer  = m("llama.block_count");
    this.dim     = m("llama.embedding_length");
    this.nHead   = m("llama.attention.head_count");
    this.headDim = m("llama.attention.key_length", this.dim / this.nHead) | 0;
    this.ffn     = m("llama.feed_forward_length");
    this.vocab   = m("llama.vocab_size");
    this.ctx     = m("llama.context_length", 512);
    this.ropeBase = m("llama.rope.freq_base", 10000);
    this.eps     = m("llama.attention.layer_norm_rms_epsilon", 1e-6);
    this.tokens  = m("tokenizer.ggml.tokens", null);   // for decode → wall words
    this.bos     = m("tokenizer.ggml.bos_token_id", 1);
    this.eos     = m("tokenizer.ggml.eos_token_id", 2);

    this.W = gguf.tensors;
    this.e = new Notorch();

    // sanity — required tensors present
    for (const n of ["token_embd.weight", "output_norm.weight", "output.weight"]) {
      if (!this.W.has(n)) throw new Error(`Nanollama: missing tensor ${n}`);
    }
  }

  _w(name) {
    const t = this.W.get(name);
    if (!t) throw new Error(`Nanollama: missing tensor ${name}`);
    return this.e.tape.paramFrozen(t);
  }

  /**
   * Causal forward over a token id sequence.
   * @param {number[]|Int32Array} tokenIds
   * @returns {Tensor} logits, shape [T, vocab]
   */
  forward(tokenIds) {
    const e = this.e, T = tokenIds.length, D = this.dim;
    e.tape.clear();
    e.tape.start();

    const ids = e.tape.leaf(new Tensor(Float32Array.from(tokenIds), [T]));
    let h = e.embedding(this._w("token_embd.weight"), ids, T, D);

    for (let L = 0; L < this.nLayer; L++) {
      const pfx = `blk.${L}.`;
      // ── attention sub-block (pre-norm + residual) ──
      const xn = e.seqRmsnorm(h, this._w(pfx + "attn_norm.weight"), T, D, this.eps);
      let q = e.seqLinear(this._w(pfx + "attn_q.weight"), xn, T);
      let k = e.seqLinear(this._w(pfx + "attn_k.weight"), xn, T);
      const v = e.seqLinear(this._w(pfx + "attn_v.weight"), xn, T);
      q = e.rope(q, T, this.headDim, this.ropeBase);
      k = e.rope(k, T, this.headDim, this.ropeBase);
      const att = e.attention(q, k, v, T, this.headDim);   // MH causal, nHead heads
      const proj = e.seqLinear(this._w(pfx + "attn_output.weight"), att, T);
      h = e.add(h, proj);
      // ── FFN sub-block (pre-norm + residual), SwiGLU ──
      const xn2 = e.seqRmsnorm(h, this._w(pfx + "ffn_norm.weight"), T, D, this.eps);
      // swigluFFN(x, gate=W1, down=W2, up=W3, T): silu(W1·x) * (W3·x) → W2
      const ff = e.swigluFFN(xn2,
        this._w(pfx + "ffn_gate.weight"),
        this._w(pfx + "ffn_down.weight"),
        this._w(pfx + "ffn_up.weight"), T);
      h = e.add(h, ff);
    }

    h = e.seqRmsnorm(h, this._w("output_norm.weight"), T, D, this.eps);
    const logitsIdx = e.seqLinear(this._w("output.weight"), h, T);
    return e.get(logitsIdx);
  }

  /** Softmax over the last-position logits → Float32Array [vocab]. */
  lastProbs(tokenIds) {
    const logits = this.forward(tokenIds);
    const off = (logits.len - this.vocab);
    let mx = -Infinity;
    for (let j = 0; j < this.vocab; j++) { const v = logits.data[off + j]; if (v > mx) mx = v; }
    const p = new Float32Array(this.vocab);
    let sum = 0;
    for (let j = 0; j < this.vocab; j++) { p[j] = Math.exp(logits.data[off + j] - mx); sum += p[j]; }
    for (let j = 0; j < this.vocab; j++) p[j] /= sum;
    return p;
  }

  /** Shannon entropy (nats) of a probability vector — for the HUD. */
  static entropy(probs) {
    let h = 0;
    for (let j = 0; j < probs.length; j++) { const p = probs[j]; if (p > 1e-12) h -= p * Math.log(p); }
    return h;
  }

  /** SentencePiece piece for an id (▁ → space), or "" for control/byte. */
  decode(id) {
    if (!this.tokens || id < 0 || id >= this.tokens.length) return "";
    return this.tokens[id].replace(/▁/g, " ");
  }
}

/** Convenience: fetch a GGUF URL → Nanollama. */
export async function loadNanollama(url) {
  const res = await fetch(url);
  const ab = await res.arrayBuffer();
  return new Nanollama(loadGGUF(ab));
}
