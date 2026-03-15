# MIDIForge: Final Research Survey

**Date:** 2026-03-16
**Status:** CONDITIONAL GO (5/10 confidence)
**Process:** 6 specialist agents → Devil's Advocate Round 1 → Revisions → Devil's Advocate Round 2 scorecard

---

## 1. Executive Summary

**The core idea:** MIDIForge converts AI-generated music (Suno, Udio) into editable MIDI, re-renders it through VSTi synthesizers, and uses learned quality signals to iteratively improve the output — giving producers stem-level control over AI-composed music.

**DA Round 2 confidence: 5/10 — Conditional viability.** The team can build a working pipeline (8/10), output quality being useful is uncertain (6/10), RL improving quality beyond Best-of-N is unlikely near-term (3/10), and achieving "studio quality" is aspirational (2/10). The project proceeds only if four conditions are met in the first month (see Section 4).

**Top 3 approaches that survived scrutiny:**
1. **Best-of-N reranking with MAA Production Quality** — proven, safe, no reward hacking risk (Agents 2, 5)
2. **VSTi pair training data for audio quality transforms** — copyright-clean, generator-independent, fastest path to validation (Agent 6)
3. **"Editable MIDI from AI music" value proposition** — survives Suno v6 improvements, different market than audio quality (Agent 1)

---

## 2. Ideas That Survived Scrutiny

### 2.1 Best-of-N Reranking with Learned Quality Scorers

**What it is:** Generate N rendering variants (different VSTi presets, mixing parameters), score each with MAA Production Quality or CMI-RM, select the best. No RL training required — pure inference-time selection.

**Evidence level:** [PROVEN] — CMI-RewardBench demonstrates monotonic improvement from N=1 to N=10. MR-FlowDPO shows Best-of-N + DPO yields +16.7% improvement.

**DA's strongest attack:** "MAA PQ at r~0.6-0.7 on synthetic music explains only 36-49% of quality variance." The scorer is noisy.

**Why it survived:** Even a noisy ranker picks the best of a small set reasonably well. Selection from a bounded set is fundamentally safer than optimizing unboundedly against a proxy reward. Every agent converged on "selection before optimization." This is the consensus strategy.

**MVE to validate:** Generate 5 rendering variants per song (10 songs), score with MAA PQ, have 5 humans rank. If Spearman rho > 0.5 between MAA PQ ranking and human ranking, the signal is usable. Cost: ~$300, 1 week.

---

### 2.2 VSTi Pair Training Data for Audio Quality Transforms

**What it is:** Render the same MIDI through low-quality VSTi (FluidSynth/GeneralUser soundfont) and high-quality VSTi (Vital, Surge XT, Spitfire LABS). Train an AudioSR-style enhancement model on these perfectly-aligned pairs to learn a general quality transform.

**Evidence level:** [EVIDENCED] — All components are proven individually (DawDreamer rendering, AudioSR architecture, paired training). The composition — whether a quality transform trained on VSTi pairs generalizes to AI-generated audio — is unvalidated.

**DA's strongest attack:** "A model trained on FluidSynth→Vital may learn 'add Vital's harmonics' rather than 'add professional-sounding harmonics.' The quality transform may not generalize to Suno audio, which has fundamentally different artifacts."

**Why it survived:** The dataset is independently valuable, copyright-clean, and generator-independent. Even if it doesn't generalize to Suno, it creates a reusable asset. Mitigation for generalization: include neural-vocoder-degraded studio recordings in training to simulate AI-generation artifacts.

**MVE to validate:** Fine-tune AudioSR on 500 FluidSynth→Vital pairs. Test on held-out VSTi pairs AND 10 Suno songs. If Suno audio quality improves (measured by FAD and listening test), concept is validated. Cost: ~$100, 1 week.

---

### 2.3 "Editable MIDI from AI Music" (Transcription Pipeline)

**What it is:** BS-RoFormer stem separation → YourMT3+ per-stem transcription → MIDI export. Enables producers to change chords, swap instruments, adjust timing, and import into DAWs. Value proposition is editability, not audio quality improvement.

**Evidence level:** [PROVEN] for components — BS-RoFormer (SOTA separation), YourMT3+ (74.84 F1 on Slakh2100, proven architecture), MusicFM encoder (available on HuggingFace). [SPECULATIVE] for performance on AI-generated audio specifically.

**DA's strongest attack:** "YourMT3+ achieves <10% F1 on non-primary instruments in RWC-Pop. Most Suno output is pop/rock — exactly the genres where transcription fails hardest." Also: "Suno audio doesn't have real stems — BS-RoFormer separating AI audio is unvalidated."

**Why it survived:** The <10% F1 number is for mixture transcription without separation. With stem separation, numbers jump to 74-83 F1 on Slakh2100. More importantly, the "editable MIDI" value proposition survives even imperfect transcription — producers can manually fix transcription errors. This value survives Suno v6 quality improvements because AI generators produce audio, not editable MIDI.

**MVE to validate:** Run YourMT3+ on 20 Suno songs (5 per genre), measure F1 on 5 manually-annotated songs. If best F1 > 50%, proceed. If < 40%, kill transcription-based approach. Cost: ~$500, 1 week.

---

### 2.4 Domain Adaptation via Fine-Tuning on Suno Audio

**What it is:** Generate thousands of Suno songs, extract their (noisy) MIDI exports, use as weak supervision to fine-tune YourMT3+ specifically for the Suno audio domain. Bridges the gap between training data (MAESTRO/Slakh) and target data (AI-generated audio).

**Evidence level:** [EVIDENCED] — Noisy label training is well-established. Two-stage approach (unsupervised encoder adaptation + supervised decoder with cleanlab filtering) reduces risk from systematic label errors.

**DA's strongest attack:** "Suno MIDI has 'incomplete chords, misaligned rhythms, oversimplified passages' — these are structured errors, not random noise. Confident learning assumes random label noise and won't fix systematic bias."

**Why it survived:** The primary value is domain adaptation of the encoder (learning what Suno audio sounds like), not decoder supervision from noisy labels. Validation gate: manually evaluate 100 Suno MIDI exports. If note-level F1 of Suno MIDI vs. human annotation < 40%, kill this approach before investing in training.

**MVE to validate:** Manual annotation of 50 Suno songs (2 annotators, ~$500). Compute F1 of Suno's own MIDI export. Decision gate at F1 threshold. Cost: ~$1,000, 2 weeks.

---

### 2.5 Text-Prompt Conditioning for Transcription

**What it is:** Provide the transcription model with metadata from the generation prompt (genre, instruments, tempo) to reduce instrument identification ambiguity and constrain the search space.

**Evidence level:** [EVIDENCED] — Cross-attention conditioning is standard in modern architectures. Suno/Udio users provide text prompts, so metadata is free.

**DA's strongest attack:** None — DA rated this REAL with "simple to implement, clear benefit, low risk."

**Why it survived:** Universally accepted. Low implementation cost, high potential payoff. No controversy.

**MVE to validate:** Add text encoder to YourMT3+ decoder, compare F1 with/without conditioning on 50 test songs. Estimated implementation: 1-2 weeks.

---

### 2.6 Ensemble Multi-Model Voting

**What it is:** Run multiple transcription models (YourMT3+ for polyphony, Basic Pitch for vocals/melody, dedicated drum transcription) and merge results with confidence-weighted voting.

**Evidence level:** [EVIDENCED] — Ensemble methods consistently outperform individual models. No model training required.

**DA's strongest attack:** None — DA rated this REAL.

**Why it survived:** Straightforward engineering. Uses existing models without modification. Route different stems to specialized models.

**MVE to validate:** Compare single-model vs. ensemble on 20 test songs. Cost: ~$0 (inference only), 3-5 days.

---

### 2.7 Instruction-Following Audio Enhancement

**What it is:** Text-conditioned audio enhancement model (AUDIT-style architecture) that follows natural-language instructions like "make the drums punchier" or "add warmth."

**Evidence level:** [PROVEN] — AUDIT (NeurIPS 2023), Audio Prompt Adapter (ISMIR 2024) demonstrate the paradigm. SonicMaster extends to music restoration/mastering.

**DA's strongest attack:** "SonicMaster is not peer-reviewed." Addressed by citing peer-reviewed alternatives (AUDIT, Audio Prompt Adapter).

**Why it survived:** The UX differentiator. Controllable enhancement has value even on studio-quality audio. Producers always want creative control. Survives Suno v6.

**MVE to validate:** Create 500 training triplets from VSTi pair data. Fine-tune AUDIT on enhancement instructions. Test on Suno audio. Cost: ~$200, 2 weeks.

---

### 2.8 MIDI-Conditioned Codec Generation (Hybrid Path)

**What it is:** Feed refined MIDI + timbre reference audio into a MIDI-VALLE-style model to generate codec tokens directly, bypassing VSTi rendering entirely. MIDI provides structure; codec captures acoustic realization.

**Evidence level:** [PROVEN] for piano (MIDI-VALLE, ISMIR 2025). [SPECULATIVE] for multi-instrument.

**DA's strongest attack:** "Only proven for piano. Multi-instrument generalization is a major leap with zero evidence."

**Why it survived:** Eliminates both the VSTi rendering bottleneck and codec encode-decode quality loss. Best long-term architecture. Piano-first is a viable launch strategy.

**MVE to validate:** Reproduce MIDI-VALLE on piano subset. Cost: ~$300 compute, 2 weeks.

---

### 2.9 Tiered Evaluation Architecture

**What it is:** Three-tier quality assessment: (1) Hard gates — artifact detector + format rules, (2) Learned scorer — MAA PQ for Best-of-N selection, (3) Periodic human calibration — 50 pairwise comparisons every 1-2 weeks.

**Evidence level:** [EVIDENCED] — Each tier uses proven components. The composition replaces the v1 6-component R_total formula.

**DA's strongest attack:** "MAA PQ correlation will be weaker on synthetic music (~0.6-0.7). The window aggregation formula is speculative."

**Why it survived:** Dramatically simpler and more honest than the original proposal. Doesn't claim to solve the reward model problem — explicitly manages it through periodic human recalibration.

**MVE to validate:** Score 50 clips (5 variants of 10 songs) with MAA PQ. Collect human preferences. Measure Spearman rho. Cost: ~$300, 1 week.

---

### 2.10 DPO/GRPO for MIDI Quality (Gated Behind Prerequisites)

**What it is:** DPO bootstrapping with CLaMP 2 evaluator, followed by online GRPO refinement with KL penalty (β=0.04).

**Evidence level:** [PROVEN] for mechanism — SMART (GRPO on piano), NotaGen (DPO on multi-instrument), MR-FlowDPO (+16.7% improvement). [SPECULATIVE] for application to transcription refinement.

**DA's strongest attack:** "RL depends on unreliable reward signal. If the reward is broken, RL optimizes the wrong thing. This is building on quicksand."

**Why it survived:** Gated behind strict prerequisites: (1) pipeline works without RL, (2) reward correlates with human judgment, (3) Best-of-N shows improvement first. RL is earned, not assumed. Constrained to well-defined sub-objectives (note accuracy, timing alignment) where reward is reliable.

**MVE to validate:** 100 piano MIDIs, Best-of-10 with MAA scoring, DPO on preference pairs, GRPO for 200 steps. If GRPO preferred >55% over baseline in blind A/B, proceed. Cost: ~$50, 1 week.

---

## 3. Ideas That Were Killed (and Why)

| Idea | Source | Reason for Kill |
|------|--------|----------------|
| Access AI generator internals | Agent 1 | Suno/Udio are closed-source. Period. |
| Hierarchical multi-agent RL (conductor) | Agent 2 | PhD thesis scope, not product feature. Replaced with rule-based constraints. |
| Self-play adversarial competition | Agent 2 | No evidence for music quality; likely converges to narrow style. |
| Constitutional AI for music quality | Agent 2 | LLMs can't reliably judge music (65.8% accuracy vs. 78.2% for specialized models). |
| Cross-domain transfer from robotics | Agent 2 | "Music is fundamentally different from robots" — Agent 2's own words. |
| Universal instrument adapter | Agent 3 | Meta-learning across arbitrary VSTi is unsolved. Replaced with preset selection. |
| Multi-agent VSTi orchestra | Agent 3 | Same intractability as hierarchical RL. |
| Neural VSTi emulator (full waveform) | Agent 3 | Embedding matching ≠ waveform-accurate emulation. Downgraded to "proxy for sound matching." |
| Codec-to-codec translation | Agent 4 | No paired data exists. Creating it is circular. |
| Codec latent arithmetic | Agent 4 | Zero experimental validation. Classification ≠ compositionality. |
| Codec latent space as RL state (general) | Agent 4 | Enormous action space, intractable optimization. Constrained variant survives as research only. |
| Physiological signals (EEG/GSR) | Agent 5 | Lab-bound, expensive, insufficient accuracy, wrong timescale. |
| 6-component R_total reward formula | Agent 5 | False precision. Intractable Pareto optimization. Replaced with tiered evaluation. |
| AlphaFold-style recycling | Agent 6 | Compelling analogy, zero audio validation. |
| Video frame interpolation → audio | Agent 6 | Forced analogy. Audio doesn't have "frames." |
| Browser extension deployment | Agent 6 | WebAssembly can't run diffusion models. "3-5 years away." |
| Image restoration on spectrograms | Agent 6 | Wrong statistical priors. Self-contradicted in same report. |
| Multi-agent debate for enhancement | Agent 6 | 4-5x compute for marginal gains. |

---

## 4. The Honest Research Roadmap

### Phase 1: MVE Gates (Weeks 1-4)

**Goal:** Validate or kill core assumptions before committing resources.

| Week | Experiment | Owner | GO/NO-GO Gate | Cost |
|------|-----------|-------|---------------|------|
| 1 | Re-rendering test: Best transcription of 20 Suno songs → VSTi → blind A/B vs. original | Agent 1 + 3 | If VSTi output is unusable, pivot to pure audio enhancement | $500 |
| 1 | VSTi pair data pipeline: Render 500 MIDIs through FluidSynth + Vital, fine-tune AudioSR | Agent 6 | If quality transform doesn't improve Suno audio, revisit training data strategy | $100 |
| 2 | Measure actual F1 of YourMT3+ on 20 Suno songs (5 manually annotated) | Agent 1 | F1 < 40% on pop/rock → pivot away from transcription | $500 |
| 2 | Validate Suno MIDI export quality (50 songs, 2 annotators) | Agent 1 | Suno MIDI F1 < 40% vs. human → kill fine-tuning on Suno MIDI | $500 |
| 3 | MAA PQ correlation test: 50 clips, 250 human ratings | Agent 5 | Spearman rho < 0.5 → no automated quality signal; human-only eval | $300 |
| 3 | Codec round-trip test: Encode/decode 20 Suno songs, measure VISQOL | Agent 4 | VISQOL < 3.5 → kill codec editing entirely | $100 |
| 4 | **Commit to ONE value proposition** based on results | Team | No commitment → project drifts | $0 |

**Minimum viable deliverable:** Measured F1 on Suno audio, measured VSTi re-render quality, measured reward model correlation. GO/NO-GO decision on project direction.

**Risk mitigation:** Each experiment has explicit kill signals. Total Phase 1 cost: ~$2,000. If all gates fail, the project is invalidated at minimal cost.

---

### Phase 2: Core Implementation (Weeks 5-14, for ideas that passed gates)

**Pathway A — "Editable MIDI" (if transcription F1 > 50%)**

| Week | Task | Deliverable |
|------|------|-------------|
| 5-6 | Domain adaptation: Fine-tune YourMT3+ on Suno audio (if Suno MIDI quality validated) | Domain-adapted transcription model |
| 5-6 | Text-prompt conditioning for instrument disambiguation | Conditioned transcription model |
| 7-8 | Ensemble pipeline: per-stem specialized models with voting | Multi-model transcription system |
| 9-10 | Score-informed velocity refinement + monophonic pitch bend extraction | Expressive MIDI output |
| 11-12 | Best-of-N VSTi rendering: preset selection + MAA PQ scoring | Quality-selected re-renders |
| 13-14 | DawDreamer + Pedalboard mixing pipeline, end-to-end integration | Complete pipeline |

**Pathway B — "Audio Enhancement" (if transcription fails or VSTi quality insufficient)**

| Week | Task | Deliverable |
|------|------|-------------|
| 5-6 | Scale VSTi pair training data to 10K+ pairs with AI-artifact augmentation | Enhanced training dataset |
| 7-8 | Train AudioSR-style enhancement model + instruction-following variant | Enhancement model |
| 9-10 | MIDI-conditioned enhancement (MIDI as structural prior for quality model) | MIDI-guided enhancer |
| 11-12 | Best-of-N selection with MAA PQ + human calibration | Quality-selected outputs |
| 13-14 | Consistency distillation for deployment speed | Fast inference model |

**GO/NO-GO GATE (Week 14):** Blind A/B test with 30 listeners, 20 songs. MIDIForge output preferred over Suno original ≥ 40% of the time. If not, reassess scope.

**Minimum viable deliverable:** Working end-to-end pipeline producing output that is at least comparable to Suno for 1-2 genres.

**Risk mitigation:** Pathway B is the fallback if Pathway A's transcription quality is insufficient. Both share the VSTi pair data asset and evaluation infrastructure.

---

### Phase 3: Optimization and Evaluation (Weeks 15-20)

**Pre-registered success criteria:**
- Note-level F1 ≥ 65% on Suno pop/rock audio (Pathway A)
- Enhancement model preferred over original ≥ 50% of the time (Pathway B)
- MAA PQ score improvement ≥ 0.5 points on average
- No increase in detected artifacts post-processing

| Week | Task | Deliverable |
|------|------|-------------|
| 15-16 | DPO bootstrapping on preference pairs (if reward correlation validated) | DPO-aligned model |
| 17-18 | GRPO refinement with GAPT discriminator (if DPO shows improvement) | RL-refined model |
| 17-18 | MIDI-VALLE experiments for piano (hybrid codec path) | Piano synthesis capability |
| 19-20 | Final evaluation: 100 songs, 50 listeners, MUSHRA protocol | Publication-ready results |

**GO/NO-GO GATE:** RL output preferred over Best-of-N output ≥ 55% of the time. If not, ship Best-of-N version (RL adds no value).

**Minimum viable deliverable:** Evaluated system with quantified performance metrics and honest assessment of capabilities and limitations.

**Risk mitigation/fallback:** If RL fails, ship the pipeline with Best-of-N selection. The core product (editable MIDI + controllable re-rendering) has value without RL.

---

## 5. Risk Register (Top 10, ordered by severity × likelihood)

| # | Risk | Severity | Likelihood | S×L | Mitigation |
|---|------|----------|------------|-----|------------|
| 1 | **Transcription F1 on Suno pop/rock is < 40%** | Critical | High (50-60%) | **30** | Phase 1 MVE measures this. Fallback: Suno's own MIDI + cleanup, or pivot to pure audio enhancement. |
| 2 | **VSTi re-rendering sounds worse than Suno original** | Critical | Medium-High (40-50%) | **22** | Phase 1 A/B test. Reframe value as editability, not quality. Users bring own commercial VSTi. |
| 3 | **Suno v6/v7 achieves near-studio quality, shrinking addressable problem** | High | High (60%) | **18** | Position as controllability tool, not quality improvement. Generalize beyond Suno. |
| 4 | **Reward model scores don't correlate with "sounds professional" on MIDIForge outputs** | Critical | Medium (40%) | **16** | Phase 1 correlation test. Fallback: human-only evaluation at $5/song. |
| 5 | **Domain gap between training data and AI audio is insurmountable** | Critical | Medium (30-40%) | **14** | Curriculum learning, Suno domain adaptation, VSTi pair data with AI-artifact augmentation. |
| 6 | **Goodhart collapse if RL is attempted** | High | High (70%) | **14** | Gate RL behind Best-of-N validation. Strict KL penalty. Early stopping. Monitor human eval divergence. |
| 7 | **Stem separation degrades AI audio quality** | High | Medium (25-35%) | **10** | Compare Suno's own stems vs. BS-RoFormer. If separation hurts, use mixture-mode transcription. |
| 8 | **VSTi rendering pipeline instability at scale** | Medium | Medium (30%) | **9** | Pin plugin versions. Process isolation via multiprocessing. Validate every render output. |
| 9 | **Pop/rock genre failure (all benchmarks are classical/jazz)** | Medium | High (50-60%) | **8** | Genre-conditional routing. Launch for piano/classical first if pop fails. |
| 10 | **Suno API changes break data generation pipeline** | Medium | Medium (25%) | **6** | Cache corpus early (Month 1). Design for multiple AI generator sources. |

---

## 6. The Day 1 Experiment

### VSTi Pair Enhancement + Suno Generalization Test

**Why this first:** It answers the most fundamental question — "Can we make AI-generated music sound better at all?" — without requiring transcription accuracy, reward model correlation, RL debugging, or VSTi pipeline engineering.

**Setup (1 person, 1 day):**
1. Install DawDreamer + FluidSynth (GeneralUser GS soundfont) + Vital (free tier)
2. Select 500 MIDI files from MAESTRO
3. Render each through both VSTi → 1,000 audio files, 500 aligned pairs

**Training (1 person, 2 days):**
4. Clone AudioSR repository ([GitHub](https://github.com/haoheliu/versatile_audio_super_resolution))
5. Fine-tune on paired data: input = FluidSynth render, target = Vital render
6. Train for 10-20K steps on a single A100 (~4-8 hours)

**Evaluation (1 person, 2 days):**
7. Test on 50 held-out FluidSynth renders → does enhancement approach Vital quality?
8. **Critical test:** Enhance 10 Suno-generated audio files. Does the quality transform generalize?
9. Blind A/B comparison with 5-10 listeners:
   - (a) Suno original vs. (b) enhanced Suno
   - "Which sounds more like a professional studio recording?"

**Decision matrix:**

| Result | Next Step |
|--------|-----------|
| Enhanced Suno preferred ≥ 60% | Core concept validated. Proceed to full pipeline. |
| Enhanced Suno preferred 40-60% | Weak signal. Add AI-artifact augmentation to training, retry. |
| Enhanced Suno preferred < 40% or sounds worse | Quality transform doesn't generalize. Pivot to MIDI-only value prop. |
| Enhancement improves FluidSynth but not Suno | Domain gap is real. Include vocoder-degraded studio recordings in training. |

**Total cost:** ~$50-100 in GPU rental. Zero licensing cost. 5 person-days.

**What this proves:** Whether learned audio quality transforms apply to AI-generated music.
**What this does NOT prove:** Transcription accuracy, RL feasibility, full pipeline quality.

---

## 7. Prioritized Reading List (Top 15 Papers, Implementation-Critical)

| # | Paper | Why It's Critical | Year |
|---|-------|-------------------|------|
| 1 | [YourMT3+: Multi-instrument Transcription](https://arxiv.org/abs/2407.04822) | Base transcription model. Architecture, training, benchmarks. | 2024 |
| 2 | [SMART: Symbolic Music Audio Reward Tuning](https://arxiv.org/abs/2504.16839) | Proves MIDI→render→reward→RL loop. Also demonstrates Goodhart failure. | 2025 |
| 3 | [CMI-RewardBench](https://arxiv.org/abs/2603.00610) | Best music reward model benchmark. CMI-RM architecture. Best-of-N validation. | 2026 |
| 4 | [Meta Audiobox Aesthetics](https://arxiv.org/abs/2502.05139) | Primary quality scorer (MAA PQ). Architecture, training data, limitations. | 2025 |
| 5 | [NotaGen + CLaMP-DPO](https://arxiv.org/abs/2502.18008) | DPO for symbolic music without human labels. CLaMP 2 as automatic evaluator. | 2025 |
| 6 | [MR-FlowDPO](https://arxiv.org/abs/2512.10264) | Multi-reward DPO for music generation. +16.7% improvement. Proven at scale. | 2025 |
| 7 | [GAPT: Generative Adversarial Post-Training](https://arxiv.org/abs/2511.17879) | Only demonstrated solution to diversity collapse in music RL. | 2025 |
| 8 | [MIDI-VALLE](https://arxiv.org/abs/2507.08530) | MIDI + audio prompt → codec synthesis. Best hybrid architecture. Piano-proven. | 2025 |
| 9 | [AudioSR: Versatile Audio Super Resolution](https://arxiv.org/abs/2309.07314) | Baseline enhancement model. Architecture for fine-tuning on VSTi pairs. | 2023 |
| 10 | [FlashSR: Single-Step Audio SR](https://arxiv.org/abs/2501.10807) | Consistency distillation for deployment. 22x faster than AudioSR. | 2025 |
| 11 | [A Fourier Explanation of AI-Music Artifacts](https://arxiv.org/abs/2506.19108) | Proves AI audio has systematic spectral artifacts. >99% detection. | 2025 |
| 12 | [MusicFM: Foundation Model for Music](https://arxiv.org/abs/2411.01135) | Best encoder backbone for transcription. Weights available on HuggingFace. | 2024 |
| 13 | [Token-Based Audio Inpainting via Discrete Diffusion](https://arxiv.org/abs/2507.08333) | Codec-space inpainting on music. Proven on MusicNet/MAESTRO. | 2025 |
| 14 | [AUDIT: Audio Editing by Following Instructions](https://arxiv.org/abs/2304.00830) | Instruction-following audio editing architecture. Training recipe. | 2023 |
| 15 | [Catastrophic Goodhart (NeurIPS 2024)](https://arxiv.org/abs/2407.14503) | Why KL regularization fails with heavy-tailed reward errors. Essential reading before RL. | 2024 |

---

## 8. Minimum Viable Tech Stack (Only Proven, Necessary Tools)

### Transcription
| Tool | Purpose | License | Status |
|------|---------|---------|--------|
| [YourMT3+](https://github.com/mimbres/YourMT3) | Multi-instrument transcription | Apache 2.0 | [PROVEN] |
| [MusicFM](https://huggingface.co/tky823/MusicFM) | Encoder backbone (FMA-pretrained weights) | Open | [PROVEN] |
| [Basic Pitch](https://github.com/spotify/basic-pitch) | Vocal/melody transcription (per-stem) | Apache 2.0 | [PROVEN] |
| [BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) | Stem separation | MIT | [PROVEN] |

### VSTi Rendering
| Tool | Purpose | License | Status |
|------|---------|---------|--------|
| [DawDreamer](https://github.com/DBraun/DawDreamer) | Headless VST3 hosting + DAG rendering | GPLv3 | [PROVEN] |
| [Pedalboard](https://github.com/spotify/pedalboard) | Effects chain + mixing | GPLv3 | [PROVEN] |
| [Surge XT](https://surge-synthesizer.github.io/) | Wavetable/hybrid synthesis | GPLv3 | [PROVEN headless] |
| [Vital](https://vital.audio/) | Wavetable synthesis | GPLv3 | [PROVEN headless] |
| [Dexed](https://asb2m10.github.io/dexed/) | FM synthesis (DX7) | GPLv3 | [PROVEN headless] |
| [sfizz](https://github.com/sfztools/sfizz) + [VSCO2 CE](https://versilian-studios.com/vsco-community/) | Sample-based orchestral (SFZ) | BSD-2 / CC0 | [PROVEN] |

### Evaluation
| Tool | Purpose | License | Status |
|------|---------|---------|--------|
| [audiobox-aesthetics](https://github.com/facebookresearch/audiobox-aesthetics) | MAA quality scoring (PQ dimension) | MIT | [PROVEN] |
| [KADTK](https://github.com/YoonjinXD/kadtk) | Kernel Audio Distance (better than FAD) | Open | [PROVEN] |
| [stable-audio-metrics](https://github.com/Stability-AI/stable-audio-metrics) | CLAP score computation | Open | [PROVEN] |

### Enhancement (Phase 2)
| Tool | Purpose | License | Status |
|------|---------|---------|--------|
| [AudioSR](https://github.com/haoheliu/versatile_audio_super_resolution) | Base enhancement model for fine-tuning | Open | [PROVEN] |
| [EnCodec](https://github.com/facebookresearch/encodec) | Audio codec for token-based editing | MIT | [PROVEN] |

### RL (Phase 3, gated)
| Tool | Purpose | License | Status |
|------|---------|---------|--------|
| [Aria](https://github.com/EleutherAI/aria) | Open-source piano model (LLaMA-based) | Open | [PROVEN] |
| [cleanlab](https://github.com/cleanlab/cleanlab) | Noisy label detection/filtering | AGPLv3 | [PROVEN] |

---

## 9. Open Questions

### Critical (Must Answer in Phase 1)

1. **What is the actual F1 of YourMT3+ on Suno-generated pop/rock audio?** No benchmark exists. This is the single most important unknown.

2. **Does VSTi re-rendering produce output that a producer would use?** Not "is it identical" — "is it useful?" Blind A/B test needed.

3. **Does MAA Production Quality correlate with human quality judgment on AI-enhanced audio?** r~0.887 on natural music; unknown on MIDIForge outputs.

4. **Does a quality transform trained on VSTi pairs generalize to AI-generated audio?** The VSTi pair concept is the fastest path to validation but relies on this unproven assumption.

5. **Is stem separation helpful or harmful for AI-generated audio?** AI audio doesn't have real stems. Separation may hallucinate boundaries.

### Important (Phase 2)

6. **How much does Suno's MIDI export quality vary by genre?** Piano may be accurate; electronic may be unusable.

7. **Can MIDI-VALLE scale beyond piano to multi-instrument?** Best long-term architecture but piano-only so far.

8. **Does the "editable MIDI" value proposition have paying customers?** Different product from "make AI music sound better."

### Strategic

9. **When will Suno v6 launch and what quality level will it achieve?** MIDIForge's enhancement value prop is inversely correlated with generator quality.

10. **Is there a path to real-time processing?** Consistency distillation (FlashSR, AudioLCM) makes this feasible for enhancement; VSTi rendering is already faster-than-realtime.

11. **Who are the actual users?** Professional producers with their own VSTi? Hobbyists who want better AI music? Researchers? The answer shapes every technical decision.

---

## 10. Appendix: Full Debate Trail

### A. Transcription Approach (Agent 1)

**Original claim:** "Fine-tune YourMT3+ on Suno's own MIDI exports — Feasibility: HIGH. The single most impactful thing a small team could do."

**DA attack:** Suno's MIDI has "incomplete chords, misaligned rhythms, oversimplified passages" — systematic errors, not random noise. Confident learning won't fix them. Also: performance estimates (85-90% F1 on Suno piano) have zero basis.

**Agent defense:** Two-stage approach — unsupervised encoder adaptation (learns Suno audio domain) + supervised decoder with cleanlab filtering. Added validation gate: manually evaluate 100 Suno MIDI exports first. Conceded performance estimates, replaced with honest "60-85%, must be measured."

**Verdict:** MAYBE → PROCEED WITH GATE. Downgraded from HIGH to MEDIUM-HIGH feasibility. Validation gate ($500, 1 week) must pass before committing to training.

---

### B. Stem Separation Benefit (Agent 1)

**Original claim:** "Stem separation likely provides +15-30 F1 points for non-primary instruments in complex mixes."

**DA attack:** Fabricated precision. Cross-references incomparable datasets (Slakh2100 vs. RWC-Pop). No ablation directly measures this.

**Agent defense:** Conceded the specific range. Cited Jointist framework as evidence of mutual benefit. Acknowledged this is a gap the MVE must fill.

**Verdict:** CONCEDED. Claim withdrawn. MVE will measure the actual delta.

---

### C. RL for MIDIForge (Agent 2)

**Original claim:** Full pipeline with RL — feasibility 35%. Hierarchical multi-agent RL with conductor agent coordinating melody/harmony/rhythm agents.

**DA attack:** 35% is coin-flip odds for the entire project foundation. Hierarchical RL is a PhD thesis. $1,140 compute budget is absurd. RL depends on unreliable reward signal.

**Agent defense:** Removed RL from MVP entirely. Gated behind prerequisites: pipeline works without RL, reward correlates with human judgment, Best-of-N shows improvement first. Killed hierarchical agents. Revised budget to $6-8.5K. Honest admission: "I do not have a solution that fully resolves" the reward signal problem.

**Verdict:** SCOPE DRAMATICALLY REDUCED. RL is Phase 3, gated behind two phases of validation. Hierarchical agents killed. Best-of-N is the quality strategy for months 1-3.

---

### D. Neural VSTi Emulator (Agent 3)

**Original claim:** "Neural VSTi Emulator — Feasibility: HIGH for synths with <500 parameters."

**DA attack:** Conflates embedding-space proximity with waveform-accurate emulation. The gap is massive.

**Agent defense:** Conceded. Downgraded to SPECULATIVE. Renamed to "Synthesizer Proxy for Sound Matching." Evidence from InverSynth II supports embedding-space matching only.

**Verdict:** CONCEDED and downgraded. Proxy for sound matching is EVIDENCED; full emulation is ASPIRATIONAL.

---

### E. Codec Editing as Alternative to MIDI (Agent 4)

**Original claim:** Codec editing for "keep content, fix quality" — "the most directly applicable paradigm."

**DA attack:** The report argues against its own thesis — Section 7 (weaknesses) is stronger than Section 6 (proposals). MIDI is better on 6/6 criteria. Semantic/acoustic disentanglement collapses when timbre IS content in music.

**Agent defense:** Reframed codec as complementary final stage, not MIDI alternative. Narrowed disentanglement to "same instrument, better quality" use case. Killed codec-to-codec translation, latent arithmetic, and general codec RL.

**Verdict:** REFRAMED. Codec editing survives as a post-rendering enhancement stage. Three ideas survive: source-aware codec enhancement, discrete diffusion inpainting, and MIDI-conditioned codec generation (MIDI-VALLE).

---

### F. Multi-Signal Reward Architecture (Agent 5)

**Original claim:** "R_total = w1*R_aesthetics + w2*R_alignment + w3*R_discriminator + w4*R_rules - beta*KL" with weights learned via Pareto optimization.

**DA attack:** Pareto optimization over 6+ components with different scales is intractable. The formula creates false confidence. Proposes KL + clipping despite citing Catastrophic Goodhart proving KL fails.

**Agent defense:** Killed the formula entirely. Replaced with 3-tier architecture: hard gates, learned scorer (MAA PQ for Best-of-N only), periodic human calibration. Conceded that RL on quality is premature. "The honest answer: reward models don't replace human eval. They reduce its frequency."

**Verdict:** KILLED AND REPLACED. The 3-tier architecture is dramatically simpler and more honest. DA rated this revision A- (highest grade across all agents).

---

### G. VSTi Re-Rendering Quality (Cross-Cutting)

**Original (implicit) claim:** VSTi re-rendering from transcribed MIDI produces output comparable or superior to Suno original.

**DA attack:** Agent 3's own quality comparison table shows Suno "likely wins" in 4/6 categories (piano, orchestral, guitar, full mix cohesion). Free VSTi only compete on electronic/synth.

**Agent defense:** Reframed value proposition from "sounds better" to "is editable." Producers get MIDI control — change chords, swap instruments, import to DAW. This value survives even imperfect quality. Users with commercial VSTi can raise the quality ceiling.

**Verdict:** VALUE PROPOSITION REFRAMED. The quality comparison table is honest and devastating, but editability is a valid value proposition that doesn't require quality superiority.

---

### H. Suno v6 Existential Risk (Cross-Cutting)

**Original (implicit) assumption:** AI-generated audio quality gap is durable enough for MIDIForge to be useful.

**DA attack:** Suno v5 already added Remove FX, Warp Markers, stem export. If v6 achieves near-studio quality, MIDIForge's enhancement value evaporates. Agent 6 rates this risk at 60%.

**Agent defense (multi-agent):** Three durable value propositions survive: (1) Editability — MIDI control over AI music (Agent 1), (2) Controllable enhancement — "make it sound the way YOU want" (Agent 6), (3) VSTi pair dataset — quality transforms for any audio source (Agent 6). "The bet is that generators will improve quality faster than controllability. History supports this."

**Verdict:** REAL RISK, PARTIALLY MITIGATED. Enhancement-only value prop is fragile. Editability and controllability value props survive. The project must commit to one framing by Week 4.

---

*This survey synthesizes work from 6 specialist agents, 2 rounds of adversarial review, and 14 source reports. Every claim is tagged with its evidence level: [PROVEN], [EVIDENCED], [SPECULATIVE], or [ASPIRATIONAL]. The recommended next step is to run the Day 1 Experiment (Section 6) immediately.*
