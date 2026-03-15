# Agent 6: Wildcard Thinker Report v2 — MIDIForge (Revised)

## Response to Devil's Advocate Critique

---

## Accepted Kills

The following ideas from v1 are **dead**. The DA was right.

| Killed Idea | Why |
|-------------|-----|
| AlphaFold-style recycling | My own self-critique already flagged this. Standard diffusion does iterative refinement. No novel "structure module" analog for audio. |
| Multi-agent debate for mixing | Massive inference cost, marginal quality gain. My own self-critique agreed. |
| ControlNet for Audio Enhancement | FANTASY. Building audio ControlNet is a full research project, not an enhancement trick. |
| Video frame interpolation for audio | Audio has mature interpolation techniques. Phase structure makes the analogy break. |
| Audio Debugger pipeline | Cool framing but just repackages standard artifact detection + inpainting. Not novel. |
| MIDIForge Producer Agent | Cascading dependency problem (DA's cross-cutting attack on pipeline complexity). 6 sub-agents is 6 failure modes. |
| Calibrated SDEdit for music | Noise schedule learning is research, not engineering. Music Boomerang exists but hasn't proven enhancement use case. |
| Browser extension deployment | WebGPU/WebNN too immature for production neural audio in 2026. Agree. |

**Removed from report.** What remains below are ideas that survived scrutiny.

---

## Surviving Ideas (4 Total)

### 1. Text-Conditioned Audio Enhancement (Extend SonicMaster)

**DA Rating: REAL** — "Already exists and works."

**Status:** [PROVEN] SonicMaster (Melechovsky et al., 2025) demonstrates text-conditioned flow-matching enhancement with subjective listening test validation.
- [arXiv:2508.03448](https://arxiv.org/abs/2508.03448) | [GitHub](https://github.com/AMAAI-Lab/SonicMaster) | [HuggingFace](https://huggingface.co/amaai-lab/SonicMaster)

**What's proven:**
- Flow-matching maps degraded to clean audio guided by text prompts [PROVEN]
- 19 degradation types across 5 categories trainable in a single model [PROVEN]
- Frozen FLAN-T5 text embeddings sufficient for conditioning [PROVEN]
- Human listeners prefer SonicMaster outputs over baselines [PROVEN]

**What MIDIForge adds:**
- MIDI score conditioning alongside text conditioning [SPECULATIVE — depends on transcription quality, DA's central critique is valid]
- AI-artifact-specific training data instead of generic degradations [EVIDENCED — see Idea #2]

**DA's critique accepted:** SonicMaster already handles the enhancement case. MIDIForge's differentiation via MIDI conditioning is real BUT fragile — it's only useful if transcription exceeds ~70% F1. If transcription is poor, the MIDI prior actively harms output. **This idea works with or without MIDI conditioning.** Text-conditioned enhancement alone is valuable. MIDI conditioning is a bonus when transcription is good, not a requirement.

**Concrete path:** Fork SonicMaster. Retrain on AI-artifact-specific data (Idea #2). Add optional MIDI conditioning branch to the U-Net via cross-attention. Test with and without MIDI to quantify marginal value.

**Timeline:** 4 weeks for retraining on new data. 2 additional weeks for MIDI conditioning branch.

---

### 2. AI-Artifact-Specific Degradation Functions

**DA Rating: REAL** — "Low-hanging fruit."

**DA's critique:** "No one has published a systematic study of AI music artifact types, let alone created simulation functions."

**Response:** This is exactly why it's valuable — it's a gap we can fill. Here's the concrete plan:

**Step 1: Systematic artifact characterization (Week 1)**
- Generate 500 tracks across 10 genres via Suno v5 and Udio [REAL — both have APIs]
- Compare against genre-matched studio recordings from Jamendo [REAL — SonicMaster's source]
- Measure per-frequency-band spectral differences [PROVEN technique — standard spectral analysis]
- Annotate artifact types with 3 audio engineers (8 hours each, ~$1,200 total)

**Step 2: Degradation function design (Week 2)**

Based on documented Suno artifacts ([source](https://howtopromptsuno.com/common-problems/improving-quality-of-tracks), [source](https://sunoaiwiki.com/tips/2024-05-05-how-to-improve-suno-ai-music-quality/)):

| Known Artifact | Proposed Degradation Function | Difficulty |
|----------------|------------------------------|------------|
| "Synthetic sheen" — metallic harshness at 2-4 kHz | Parametric boost at 2-4 kHz + reduce spectral flux | Easy |
| Thin highs, rolled-off air | Low-pass at 12-16 kHz + reduce harmonic richness | Easy |
| Squashed dynamics | Apply limiting + reduce crest factor | Easy |
| Artificial stereo width | Mid-side processing: reduce mid, boost side artificially | Medium |
| Vocal uncanny valley | Add formant rigidity + reduce breath noise | Medium |
| Temporal micro-glitches | Insert micro-gaps or phase jumps at random positions | Medium |
| Spectral smoothing (loss of fine detail) | Mel-spectrogram coarsen then invert | Hard |

[EVIDENCED] — The artifact types are documented in community guides. The degradation functions are [SPECULATIVE] but technically straightforward DSP operations. The hard part is calibrating them to match real AI artifacts, which is why Step 1 exists.

**Step 3: Paired dataset creation (Week 3-4)**
- Apply calibrated degradation functions to SonicMaster's 25K Jamendo tracks
- Generate AI-degraded/clean pairs
- Validate: are degraded samples perceptually similar to real Suno output? (A/B test with 10 listeners)

**Value:** This dataset is useful regardless of whether MIDIForge's full pipeline works. It's a contribution to the field.

---

### 3. Consistency Model Distillation for Deployment

**DA Rating: REAL** — "Proven technique for deployment."

**DA's critique:** "AudioLCM is for generation, not enhancement. No evidence that enhancement models distill as well."

**Response:** Fair point. Let me address directly.

**What's proven:**
- AudioLCM achieves competitive quality in 2 steps, 333x real-time [PROVEN — arXiv:2406.00356](https://arxiv.org/abs/2406.00356)
- SoundCTM enables flexible 1-step or multi-step generation [PROVEN — arXiv:2405.18503](https://arxiv.org/abs/2405.18503)
- ConsistencyTTA achieves 400x compute reduction [PROVEN]
- FlashSR distills audio super-resolution to single step, 22x speedup [PROVEN — arXiv:2501.10807](https://arxiv.org/abs/2501.10807)

**What's speculative:**
- Distilling an enhancement (not generation) model to 1-2 steps [SPECULATIVE]

**De-risking:** FlashSR IS an enhancement model (super-resolution), not a generation model, and it distills successfully to single-step. SonicMaster uses flow-matching, which is arguably easier to distill than DDPM (straighter probability paths). The architecture is amenable to distillation. [EVIDENCED]

**Concrete plan:**
1. Train multi-step SonicMaster-style enhancement model (Idea #1)
2. Apply latent consistency distillation (LCM approach) to reduce to 2-4 steps
3. Benchmark: quality degradation vs. speedup
4. If quality loss >5% PESQ, keep 4-step; if <5%, ship 2-step

**Why this matters for deployment:**
- DAW plugin requires <100ms latency for real-time preview [REAL constraint]
- API deployment needs <2s per 30-second track for practical use [REAL constraint]
- 2-step inference on consumer GPU (RTX 3060+) or Apple M2+ Neural Engine [EVIDENCED — iZotope Ozone 12, LANDR plugin already run neural models on consumer hardware]

---

### 4. Per-Frequency-Band Enhancement

**DA didn't rate this directly, but it falls under the REAL category as standard audio engineering.**

**What's proven:**
- Band-Split RNN architecture processes frequency bands independently, then recombines [PROVEN — arXiv:2209.15174](https://arxiv.org/pdf/2209.15174)
- Multiband processing is the standard approach in professional mastering [PROVEN — industry practice]
- Different AI artifacts concentrate in different frequency bands [EVIDENCED — Suno community documents 2-4 kHz harshness, thin highs, weak sub-bass]

**Why this beats monolithic enhancement:**
AI artifacts are not uniform across the spectrum. A single-model approach must learn a frequency-dependent transformation implicitly. Band-split makes it explicit, allowing:
- Aggressive artifact removal in problematic bands (2-4 kHz) without affecting clean bands
- Different enhancement strategies per band (de-harshness in upper-mids vs. harmonic enrichment in sub-bass)
- Interpretable processing: users/engineers can see and adjust per-band behavior

**Concrete architecture:**
- 8-band split (matching the frequency bands in Idea #2's artifact table)
- Lightweight U-Net per band (shared backbone, band-specific heads)
- Global coherence loss to prevent inter-band artifacts at crossover frequencies
- Total parameter count: ~1.5x single monolithic model [SPECULATIVE estimate]

**Timeline:** 2 weeks to implement band-split variant of SonicMaster architecture. 2 weeks to train and compare against monolithic baseline.

---

## Ideas Considered and Rejected After Scrutiny

| Idea | Why Rejected |
|------|-------------|
| **Score-guided enhancement (MIDI as prior)** | Moved from "core idea" to "optional add-on." DA is right: wrong MIDI is worse than no MIDI. Only viable as bonus conditioning when transcription F1 >70%, which is unproven. Enhancement must work without it. |
| **Groove injection** | DA correctly notes "technically straightforward" was unsubstantiated. The AES 2025 work on Latent Rhythm Transformation is research-stage, not deployable. Micro-timing transfer across genres is harder than I claimed. Deprioritized. |
| **Selective inpainting for artifact removal** | Requires both a reliable artifact detector AND a high-quality inpainting model. Two research problems, not one. Mask-based inpainting at >750ms gaps is unproven. |

---

## The Hard Question: Does Any Wildcard Approach Create a Durable Moat?

**Short answer: No single wildcard idea creates a moat. But the combination of Ideas #1 + #2 might.**

**The DA's "Will Suno Just Fix This?" attack is the strongest critique in the entire report.** Suno has 50-100+ engineers, hundreds of millions in funding, and access to their own model internals. If they decide to ship studio-quality output, they will.

**What Suno WON'T do:**
- Open-source their enhancement pipeline [EVIDENCED — they're moving toward licensed, closed models per Warner settlement]
- Support arbitrary text-conditioned enhancement ("make it warmer," "bring out the bass") as a post-processing step separate from generation [SPECULATIVE but consistent with their product direction as a generation platform, not a mastering platform]
- Provide per-user customization of production aesthetics [SPECULATIVE]

**Where MIDIForge has a durable (if narrow) advantage:**
1. **Post-generation enhancement as a separate tool** — Suno/Udio are generation platforms. Enhancement/mastering is a different product category. iZotope, LANDR, and Ozone exist because mastering is separate from creation. [EVIDENCED]
2. **AI-artifact-specific training data** — If we publish the artifact characterization and degradation functions (Idea #2), we become the reference dataset for this problem. First-mover advantage in data. [SPECULATIVE]
3. **Open-source community** — Suno is closed. An open-source enhancement model that works well on AI-generated music has network effects Suno can't replicate. [SPECULATIVE but see Stable Diffusion as precedent]

**Honest assessment:** If Suno v6 achieves native studio quality, MIDIForge's enhancement use case shrinks dramatically. The pivot would be toward **style transfer and customization** (applying specific production aesthetics to already-good audio) rather than quality uplift. This is a smaller but more defensible market.

---

## RISK REGISTER

| # | Risk | Likelihood | Impact | Mitigation |
|---|------|-----------|--------|------------|
| 1 | **AI generators improve faster than enhancement can add value** — Suno v6/v7 closes the quality gap, making enhancement unnecessary | HIGH | CRITICAL | Focus on customization (style transfer, text-conditioned mixing) not just quality uplift. These remain valuable even with perfect generation. Build modular — enhancement model works standalone without full MIDIForge pipeline. |
| 2 | **AI-artifact degradation functions don't match real AI artifacts** — Synthetic degradations fail to capture the actual distribution of Suno/Udio artifacts, so the model trained on them doesn't generalize to real AI audio | MEDIUM | HIGH | Validate early (Idea #2, Step 3): A/B test synthetic vs. real artifacts. If mismatch >30% (human can reliably distinguish), iterate on degradation functions before training. Include real AI audio in validation set even if not in training set. |
| 3 | **Consistency distillation degrades enhancement quality unacceptably** — 2-step models lose subtle enhancement details (dynamics, spatial quality) that matter for "studio quality" perception | MEDIUM | MEDIUM | Keep multi-step model as "offline/high-quality" mode alongside distilled "real-time" mode. Benchmark with human listeners at each distillation level. Accept that real-time and maximum quality are different products. |

---

## MINIMUM VIABLE EXPERIMENT

**For the single strongest idea (Idea #2: AI-Artifact-Specific Degradation Functions)**

**Goal:** Validate that synthetic degradation functions can create training data that improves enhancement of real AI-generated audio.

**1 person, 1 week:**

**Day 1-2: Artifact Characterization**
- Generate 100 Suno tracks across 5 genres (20 each: pop, rock, electronic, classical, hip-hop)
- Collect 100 genre-matched studio recordings from Jamendo
- Compute per-band spectral statistics: mean, variance, crest factor, spectral flux, harmonic-to-noise ratio
- Identify top 3 measurable differences between AI and studio audio

**Day 3: Degradation Function Implementation**
- Implement 3-5 degradation functions in Python (torchaudio / scipy.signal)
- Target: the top 3 measurable differences from Day 1-2
- Apply to 50 Jamendo tracks to create degraded/clean pairs

**Day 4: Perceptual Validation**
- Informal A/B test (5 listeners, 20 samples each): "Which sounds more like AI-generated music — A (real Suno) or B (synthetically degraded studio)?"
- Pass criterion: listeners at chance (50 +/- 10%) means degradation functions are convincing
- Fail criterion: listeners reliably identify synthetic degradation (>70%) means functions need work

**Day 5: Enhancement Training (Quick)**
- Fine-tune a small SonicMaster variant on the 50 degraded/clean pairs (proof of concept, not production)
- Test on held-out real Suno audio
- Measure: does enhancement improve any objective metric (PESQ, ViSQOL, spectral distance) vs. unprocessed Suno audio?

**Success criteria:**
- At least 3 measurable spectral differences identified between AI and studio audio
- At least 2 degradation functions that fool listeners at chance rate
- Enhancement model shows >0.1 PESQ improvement on real Suno audio

**Failure modes and what they tell us:**
- If no measurable differences: AI audio quality is already at studio level; project premise invalidated
- If degradation functions are obvious: need more sophisticated simulation (longer timeline)
- If enhancement doesn't transfer: domain gap between synthetic and real degradation is too large; need real paired data

**Cost:** ~$50 (Suno API credits) + 1 person-week. Zero GPU cost if using SonicMaster's pretrained weights as starting point.

---

## Summary: What Survived and Why

| Idea | DA Rating | Status | MIDIForge Role |
|------|-----------|--------|---------------|
| Text-conditioned enhancement (extend SonicMaster) | REAL | Core architecture | Primary enhancement model |
| AI-artifact-specific degradation functions | REAL | Training data strategy | Enables domain-relevant training |
| Consistency model distillation | REAL | Deployment enabler | Makes DAW plugin / API feasible |
| Per-frequency-band enhancement | REAL | Architecture choice | Handles frequency-dependent artifacts |

All four ideas are **independently valuable** and don't depend on the full MIDIForge pipeline working. Each can be implemented and validated in isolation. This is the key lesson from the DA's pipeline complexity critique: every component must deliver value alone.

---

*Revised report compiled by Agent 6 (Wildcard Thinker), March 2026. Cuts: 9 sections to 4 surviving ideas. Killed: 8 ideas. Evidence-marked throughout.*
