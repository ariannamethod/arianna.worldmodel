import { Tokenizer } from "./tokenizer.js";
import { AriannaLung } from "./model.js";

export class AMLEngine {
  constructor() {
    this.tokenizer = new Tokenizer({ maxVocab: 1024 });
    this.model = null;
    this.isReady = false;
    this.tokens = [];
    this.ctxLen = 16;
  }

  async init() {
    const res = await fetch("./data/corpus.txt");
    const text = await res.text();
    this.tokenizer.buildFromText(text);

    this.model = new AriannaLung({
      vocabSize: this.tokenizer.vocabSize(),
      dModel: 32,
      ctx: this.ctxLen,
      lr: 0.03,
      nHeads: 2
    });

    this.tokens = new Array(this.ctxLen).fill(0);
    this.isReady = true;
    console.log("AML Engine Ready. Vocab:", this.tokenizer.vocabSize());
  }

  inject(text) {
    const newTokens = this.tokenizer.encode(text);
    for (const t of newTokens) {
      this.tokens.push(t);
      if (this.tokens.length > this.ctxLen) this.tokens.shift();
    }
    return this.step();
  }

  step() {
    if (!this.isReady) return;
    const entropy = this.model.forward(this.tokens);
    return {
      entropy,
      probs: this.model.lastProbs,
      tokens: this.tokens
    };
  }

  sampleWord(seed, row, col) {
    if (!this.isReady || !this.model.lastProbs) return { word: "...", cls: "dead" };
    
    // Mix probabilities with spatial seed for variety
    const probs = this.model.lastProbs;
    const rnd = (Math.abs(Math.sin(seed + row * 31 + col * 7) * 43758.5453)) % 1;
    
    // Simple top-k/nucleus sampling logic based on spatial rnd
    // For now, let's just pick top words from the distribution
    // but filtered by the "tier" logic from the original index.html
    
    const tierFloat = col / 10;
    let wordId = 0;
    
    // High-probability tokens (destined)
    if (rnd < 0.2) {
      wordId = this.model.getArgmax();
    } else {
      // Sample from top distribution
      wordId = Math.floor(rnd * this.tokenizer.vocabSize());
    }

    const word = this.tokenizer.decode([wordId])[0] || "—";
    
    // Style based on probability
    const p = probs[wordId] || 0;
    let cls = "";
    if (p > 0.1) cls = "primed";
    else if (tierFloat < 0.3) cls = "t1";
    else if (tierFloat < 0.6) cls = "t2";
    else if (tierFloat < 0.8) cls = "t3";
    else cls = "dead";

    return { word, cls };
  }
}
