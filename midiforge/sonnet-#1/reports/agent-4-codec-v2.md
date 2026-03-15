# Agent 4 Revised Report: Codec-Based Audio Token Editing for MIDIForge

**Date:** 2026-03-16 (v2 — post-DA revision)

---

## 0. Response to Devil's Advocate Critique

### Critique 1: "Selective replacement" extrapolation beyond 750ms evidence

**Conceded in part.** The DA is right that arXiv:2507.08333 demonstrates only 750ms gaps on simple polyphonic music. I overstated by saying "replace a measure." However:

- GACELA (GAN-based) handles gaps up to 1.5 seconds. Schrödinger Bridge approaches reach 1.6s for music inpainting. [EVIDENCED]
- MusicGen PEFT inpainting (IJCAI 2024, "Arrange, Inpaint, and Refine") handles arbitrary-length segment infilling by fine-tuning MusicGen with content-based controls (drums, chords, piano). [EVIDENCED]
- "Alter an instrument's part" remains undemonstrated in token space. Source separation in token space is speculative. **I retract this specific claim.** [RETRACTED]

**Revised position:** Token-level inpainting works for gaps up to ~1.5s. Longer segment editing requires MusicGen-style infilling, not raw token surgery. Instrument-specific editing in mixed token space is not yet feasible.

### Critique 2: Circular reasoning — Section 7 destroys Section 5/8

**Conceded.** The DA correctly identifies that I argued for and against codec editing without resolving the contradiction. My revised position:

Codec editing is NOT a primary approach for MIDIForge. It is a **supplementary technique** for specific tasks where MIDI fails: timbre preservation, sonic quality enhancement, and artifact repair. The hybrid architecture remains valid only if the codec component handles sonic aspects while MIDI handles structural aspects — not as a general-purpose editing system. [SPECULATIVE — narrowed scope]

### Critique 3: DualCodec is speech-only, no music evidence

**Conceded.** DualCodec, XY-Tokenizer, DSA-Tokenizer are all speech-only. I should not have implied their disentanglement methods transfer to music without evidence. SemantiCodec remains the only codec with music support and semantic-acoustic separation. [EVIDENCED for SemantiCodec; SPECULATIVE for transfer to music]

### Critique 4: MIDI-VALLE is piano-only

**Conceded.** MIDI-VALLE demonstrates the hybrid concept for piano only. Multi-instrument timbre conditioning via codec tokens is undemonstrated. The existence proof is narrow. [EVIDENCED for piano; SPECULATIVE for multi-instrument]

### Critique 5: Training a music-specific WavTokenizer consumes the entire budget

**Partially conceded.** Training from scratch is indeed a multi-month research project. However:
- WavTokenizer is open-source with pretrained checkpoints. Fine-tuning (not training from scratch) on a music dataset is feasible in 2-4 weeks with 4-8 A100s. [EVIDENCED — standard fine-tuning practice]
- SemantiCodec already handles music. Using it off-the-shelf as the semantic codec is a zero-training option. [PROVEN]

**Revised plan:** Use SemantiCodec (off-the-shelf, music-capable) + WavTokenizer (pretrained or fine-tuned), not train from scratch.

### Critique 6: Kill Item 11 — "Kill the full codec approach unless music-specific codec demonstrated"

**Accepted with modification.** The codec approach is demoted from "primary track" to "focused experiment with kill criterion." If the MVE fails, the codec direction is abandoned.

---

## 1. Codecs SOTA — Condensed

| Codec | Tokens/s | Bitrate | Music? | Semantic-Acoustic Split? | Key Strength |
|-------|----------|---------|--------|-------------------------|-------------|
| EnCodec | 200 (4cb x 50Hz) | 1.5-24 kbps | Yes [PROVEN] | No | Best music fidelity at high bitrate |
| DAC | ~774 (9cb x 86Hz) | 8 kbps | Yes [PROVEN] | No | 44.1kHz, strong perceptual quality |
| WavTokenizer | 40-75 (1cb) | 0.9 kbps | Yes [PROVEN] | Partial (inherent) | Single codebook, 10x compression over DAC |
| SemantiCodec | 25-100 | 0.31-1.43 kbps | **Yes** [PROVEN] | **Yes** (AudioMAE + acoustic) | Only semantic codec with music support |
| Mimi | 12.5 Hz, 16cb | 1.1 kbps | No | Yes (SSL dual-stream) | Ultra-low latency streaming |
| DualCodec | Low frame rate | Variable | No | Yes (subtraction) | Best speech disentanglement |

**Music reconstruction ceiling:** EnCodec at 24 kbps is near-transparent. Below 1 kbps, complex polyphonic music degrades significantly. [PROVEN — AudioCodecBench benchmarks]

**Critical gap:** No music-specific codec with clean semantic-acoustic disentanglement comparable to DualCodec for speech. SemantiCodec is closest but uses diffusion decoder (slow) and trades acoustic fidelity for semantic richness. [EVIDENCED]

---

## 2. Token Editing — What Actually Works

### Demonstrated [PROVEN/EVIDENCED]:

1. **Inpainting gaps up to 1.5s:** Discrete diffusion on WavTokenizer tokens (arXiv:2507.08333), GACELA GAN (up to 1.5s), Schrodinger Bridge (up to 1.6s). Works on music. [EVIDENCED]

2. **Arbitrary-length segment infilling:** MusicGen PEFT fine-tuning enables inpainting with content-based controls. [EVIDENCED — IJCAI 2024]

3. **Layer-wise RVQ manipulation:** Replacing upper RVQ layers changes timbre while preserving structure. Demonstrated in speech (SpeechTokenizer, DualCodec). [EVIDENCED for speech; SPECULATIVE for music]

4. **Mask-and-predict editing:** MaskGCT parallel infilling of masked codec tokens (ICLR 2025). [PROVEN for speech]

5. **Instruction-guided audio editing:** AUDIT (NeurIPS 2023) in continuous latent space. [PROVEN]

### Retracted claims:

- ~~Instrument-specific editing in mixed token space~~ [RETRACTED]
- ~~Replacing a full measure via token surgery~~ [RETRACTED]
- ~~Cross-codec token manipulation~~ [RETRACTED — requires bridge model, not direct manipulation]

---

## 3. Hybrid MIDI + Codec — Narrowed Scope

### What MIDI-VALLE proves [EVIDENCED]:

- MIDI + codec tokens can be jointly modeled with cross-attention
- Piano-Encodec + discrete MIDI tokens -> high-fidelity piano synthesis
- 75% lower FAD than baselines
- **Limitation:** Piano only, single instrument, ~10s clips

### Revised hybrid role for MIDIForge:

The codec component handles **three specific tasks** where MIDI is insufficient:

1. **Timbre reference conditioning:** Encode reference audio -> extract acoustic tokens -> condition synthesis to match original timbre. [EVIDENCED — NCLMCTT demonstrates for single instruments]

2. **Artifact inpainting:** Detect degraded segments -> mask tokens -> infill with discrete diffusion. [EVIDENCED — up to 1.5s gaps]

3. **Quality upscaling:** Predict fine RVQ layers from coarse tokens. [EVIDENCED — coarse-to-fine is standard in MIDI-VALLE, MaskGCT]

It should NOT attempt: general-purpose audio editing, full-song structural changes, or instrument separation in token space.

---

## 4. Cross-Cutting Attack Responses

### "Token sequences 10-100x longer than MIDI makes RL state space enormous"

**Conceded that this is a real problem.** WavTokenizer at 75 tok/s: 30s = 2,250 tokens with codebook size 4096. Direct RL on individual tokens is intractable for full songs.

**Revised position:** RL operates on *editing decisions* (where to mask, what conditioning to provide), not individual tokens. A frozen infilling model (MaskGCT-style) generates the actual tokens. This reduces the action space from "choose among 4096 codebook entries per token" to "choose mask region + conditioning text." Recent work on structured policy initialization for large discrete action spaces (SAINT, arXiv:2601.04441) supports this decomposition. [SPECULATIVE but grounded in RL literature]

### "Music-specific disentangled codec doesn't exist — is hybrid buildable in 3-6 months?"

**Honest answer: Not from scratch. Pragmatic version is buildable.**

1. Use SemantiCodec off-the-shelf for semantic tokens (music-capable) [PROVEN]
2. Use WavTokenizer off-the-shelf for acoustic tokens [PROVEN]
3. Train only a lightweight **bridge model** (semantic -> acoustic conditioning) on paired encodings
4. Timeline: 2 weeks setup + 4 weeks bridge training + 2 weeks eval = 8 weeks, 1-2 people

The "disentanglement" comes from using two separate codecs, not from a single disentangled architecture. [SPECULATIVE — novel combination, components proven]

---

## 5. Kill List Responses

| Item | Decision | Rationale |
|------|----------|-----------|
| Multi-resolution editing (6c) | **KILLED** | PhD thesis, not 6-month project. DA is right. |
| Codec token interpolation (6f) | **KILLED** | Discrete spaces don't interpolate well. SoftVQ-VAE too early-stage. |
| Adversarial token refinement (6g) | **KILLED** | Straight-through estimators have known gradient bias. |
| Full codec approach as primary track | **DEMOTED** | Now contingent experiment with kill criterion (MVE). |
| RL on codec tokens (6d) | **NARROWED** | RL on editing decisions only, not raw tokens. Killed if bridge model fails. |

### Surviving ideas:

| Idea | Feasibility | Evidence |
|------|-------------|---------|
| Discrete diffusion inpainting (up to 1.5s) | HIGH | [EVIDENCED] |
| MusicGen PEFT for longer infilling | HIGH | [EVIDENCED] |
| Audio upscaling in token space | HIGH | [EVIDENCED] |
| Codec-to-codec translation | MEDIUM | [SPECULATIVE] |
| RL on editing decisions | MEDIUM | [SPECULATIVE] |

---

## 6. RISK REGISTER

### Risk 1: SemantiCodec acoustic fidelity insufficient for music refinement

**Severity:** HIGH | **Likelihood:** MEDIUM

SemantiCodec at 1.43 kbps (100 tok/s) achieves reasonable quality, but at 0.31 kbps it degrades for complex music. If decoded audio sounds worse than the Suno original, the approach is counterproductive.

**Mitigation:** Use 100 tok/s variant only. Pair with WavTokenizer for acoustic fidelity. MVE tests this directly in Week 1.

**Kill criterion:** VISQOL < 3.0 on reconstructed music after encode-decode cycle.

### Risk 2: Bridge model fails to align semantic and acoustic token streams

**Severity:** HIGH | **Likelihood:** MEDIUM

The two-codec approach requires a trained model to translate between SemantiCodec and WavTokenizer representations. Novel pairing = unknown failure modes.

**Mitigation:** Start with simplest bridge (linear projection). Use 100K+ paired encodings (trivially obtainable). Escalate to Transformer only if needed.

**Kill criterion:** < 0.7 cosine similarity between predicted and ground-truth acoustic features after 2 weeks training.

### Risk 3: Boundary artifacts at inpainting mask edges

**Severity:** MEDIUM | **Likelihood:** HIGH

Discrete token boundaries create audible glitches where infilled region meets original.

**Mitigation:** Overlapping masks with waveform-domain crossfade. Derivative-based regularization (arXiv:2507.08333). Post-processing enhancement at boundaries.

**Kill criterion:** > 30% of listeners detect boundary artifacts in A/B test.

---

## 7. MINIMUM VIABLE EXPERIMENT

**Goal:** Test whether re-encoding AI music through a semantic-preserving codec pipeline improves perceptual quality.

### Tools (all pretrained, no training required):

- SemantiCodec ([github](https://github.com/haoheliu/SemantiCodec)) — semantic extraction
- WavTokenizer ([github](https://github.com/jishengpeng/WavTokenizer)) — acoustic extraction/reconstruction
- EnCodec ([github](https://github.com/facebookresearch/encodec)) — baseline codec
- VISQOL, UTMOS — objective metrics
- Prolific — subjective listening test

### Data:

- 50 Suno tracks (diverse genres), 10-second clips
- 50 matched studio recordings (same genre/tempo, from MTG-Jamendo)

### Conditions:

- **A:** Suno original
- **B:** Suno -> SemantiCodec encode -> decode (measures semantic codec degradation)
- **C:** Suno -> SemantiCodec semantic tokens + studio -> WavTokenizer acoustic characteristics -> decode (the key test)
- **D:** Studio original (reference anchor)

### Week 1: Encode + Objective Metrics

- Day 1-2: Set up inference pipelines, encode all clips through both codecs
- Day 3-4: Generate conditions A-D, compute VISQOL/UTMOS/FAD
- Day 5: Analyze objective results. If Condition B is dramatically worse than A (VISQOL drop > 1.0), the codec degrades too much — consider killing early.

### Week 2: Subjective Evaluation

- Day 6-8: MUSHRA listening test, 30 listeners x 10 items, $450 on Prolific
- Day 9-10: Statistical analysis, decision

### Success Criteria:

| Metric | KILL | PROCEED | ACCELERATE |
|--------|------|---------|-----------|
| MUSHRA (C vs A) | C < A - 5pts | C > A | C > A + 10pts |
| VISQOL (C vs A) | C < A - 0.3 | C >= A | C > A + 0.5 |
| Listener preference C > A | < 40% | > 50% | > 65% |

### Honest Caveat:

Condition C is architecturally non-trivial. SemantiCodec and WavTokenizer have different token spaces. The simplest implementable version: decode Suno via SemantiCodec (preserving semantic content with SemantiCodec's quality profile), then re-encode through WavTokenizer. This tests whether the semantic-preservation + acoustic re-encoding pipeline improves quality — a necessary precondition for the full bridge model approach. It does NOT test true selective disentanglement (that requires Phase 2 bridge model). [SPECULATIVE — the information flow is unproven]

### Budget: ~$480 ($30 compute + $450 listening test)

### Timeline: 2 weeks, 1 person

---

## 8. Revised Recommendations (Priority-Ordered)

1. **Run MVE (2 weeks, $480).** All other work is contingent. [PRIORITY 1]
2. **If MVE proceeds:** Train bridge model (SemantiCodec semantic -> WavTokenizer acoustic). 4-6 weeks, 1 person, 4-8 A100s. [PRIORITY 2]
3. **In parallel:** Replicate discrete diffusion inpainting (arXiv:2507.08333) on diverse music data for artifact repair use case. [PRIORITY 3]
4. **If bridge + inpainting both work:** Integrate as supplementary codec track alongside MIDI pipeline. [PRIORITY 4]
5. **Defer everything else** until Priorities 1-3 validated.

---

## Key Papers

1. Token-Based Audio Inpainting via Discrete Diffusion — [arXiv:2507.08333](https://arxiv.org/abs/2507.08333)
2. MIDI-VALLE — [arXiv:2507.08530](https://arxiv.org/abs/2507.08530)
3. WavTokenizer — [ICLR 2025](https://openreview.net/forum?id=yBlVlS2Fd9)
4. SemantiCodec — [arXiv:2405.00233](https://arxiv.org/abs/2405.00233)
5. Arrange, Inpaint, and Refine — [IJCAI 2024](https://arxiv.org/abs/2402.09508)
6. MaskGCT — [ICLR 2025](https://arxiv.org/abs/2409.00750)
7. AUDIT — [NeurIPS 2023](https://arxiv.org/abs/2304.00830)
8. SAINT (RL large action spaces) — [arXiv:2601.04441](https://arxiv.org/abs/2601.04441)
9. DualCodec — [Interspeech 2025](https://arxiv.org/abs/2505.13000)
10. MERT — [arXiv:2306.00107](https://arxiv.org/abs/2306.00107)
