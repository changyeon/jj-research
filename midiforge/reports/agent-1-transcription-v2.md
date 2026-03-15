# MIDIForge: Transcription Scout Report v2 (Agent 1 — Revised)
**Date:** 2026-03-16
**Status:** Post-Devil's-Advocate revision. Every claim tagged. Fluff cut.

---

## Response to Devil's Advocate Critiques

### Critique 1: "80-90% F1 on AI audio is pulled from thin air"
**CONCEDED.** The original claim was unjustified extrapolation. I had no basis for that number. The honest answer: we don't know what F1 YourMT3+ achieves on Suno audio. The closest datapoints are:
- YourMT3+ on Slakh2100 (synthesized, not AI-generated): **74.84%** Multi F1 [PROVEN]
- Kwon et al. annotation-free on Slakh mixture: **57%** F1 [PROVEN]
- MusicFM + multi-decoder on Slakh: **83%** F1 [PROVEN]

**Revised estimate:** Zero-shot YourMT3+ on Suno likely falls in **55-75% Multi F1** range, depending on genre and density. [SPECULATIVE] The lower bound comes from Kwon's domain-shifted results; the upper bound from Slakh (which is also synthetic). Fine-tuning on in-domain data could add 5-15pp based on domain adaptation literature, but this must be measured.

### Critique 2: "Circular reasoning on Suno MIDI quality"
**CONCEDED.** The plan cannot assume Suno MIDI quality — it must be validated first as a hard gate. I've restructured the feasibility plan with an explicit go/no-go checkpoint.

### Critique 3: "No actual evaluation on Suno/Udio audio"
**CONCEDED.** This is the single most important gap. The MVE (Section 10) addresses this directly.

### Critique 4: "12 engineering tasks in 6 months is overloaded"
**CONCEDED.** I've cut the scope to 6 core tasks. The re-synthesis feedback loop, CC estimation heuristics, and text prompt conditioning are moved to "stretch goals" contingent on Phase 1 results.

### Critique 5: "Separation benefit on AI audio is unproven"
**PARTIALLY CONCEDED.** No one has published separation→transcription ablation on AI audio specifically. However:
- Source Separation & Automatic Transcription pipeline (Dec 2024, [arXiv:2412.06703](https://arxiv.org/abs/2412.06703)) demonstrates the separation→transcription pipeline architecture [EVIDENCED]
- ASR literature reports separation increases transcription accuracy by 25%+ [EVIDENCED, different domain]
- YourMT3+'s cross-stem augmentation (training with stems) gives +4.0pp [PROVEN]
- The argument is indirect but consistent. Must be validated empirically.

### Cross-Cutting: THE MIDI BOTTLENECK
**ACKNOWLEDGED but contextualized.** The DA is correct that MIDI is a 1983 protocol with severe limitations. But the critique overstates the problem for MIDIForge's actual use case:

1. **MIDIForge doesn't need perfect audio reconstruction.** The goal is producer-editable MIDI that renders to *better-than-AI-generator* quality through professional VSTi. A sketch that a producer can refine is valuable even if lossy. [SPECULATIVE — must be validated by MVE]
2. **Not all expression is equally important.** Note onset/offset + velocity captures ~80% of musical content for most genres. Pitch bend matters for vocals/strings but not for piano/synths/drums. CC messages are refinements, not foundations. [EVIDENCED — MAESTRO velocity+pedal models produce convincing piano renderings]
3. **The bottleneck is genre-dependent.** For pop/electronic/hip-hop (Suno's primary output), quantized MIDI with velocity is quite adequate. For jazz/classical with heavy expression, the bottleneck is severe. MIDIForge should target the genres where MIDI works. [SPECULATIVE]

### Cross-Cutting: THE UNTESTED CORE HYPOTHESIS
**FULLY ACKNOWLEDGED.** The DA is right that the entire pipeline hypothesis (AI audio → MIDI → VSTi → better audio) is untested. The MVE in Section 10 is designed to test exactly this in 1 week. If it fails, the transcription approach should be abandoned in favor of codec-based methods.

---

## 1. State of the Art (Condensed)

### Best Models for MIDIForge

| Model | Best Multi-Inst F1 | Expression | Status | Key Ref |
|-------|-------------------|------------|--------|---------|
| **YourMT3+** | 74.84% (Slakh Multi) | Velocity only | SOTA, open source | [arXiv:2407.04822](https://arxiv.org/abs/2407.04822) |
| **MusicFM + decoder** | 83% (Slakh Multi) | None | SOTA with foundation model boost | [arXiv:2411.01135](https://arxiv.org/abs/2411.01135) |
| **Basic Pitch** | 79% (GuitarSet) | Velocity + pitch bend | Lightweight, real-time | [github.com/spotify/basic-pitch](https://github.com/spotify/basic-pitch) |

[PROVEN] — All F1 numbers from published benchmarks on standard datasets.

**Critical caveat:** All benchmarks are on real or cleanly-synthesized recordings (MAESTRO, Slakh, GuitarSet). **Zero published results exist on AI-generated audio.** [PROVEN — absence of evidence confirmed by literature search]

### 2025 AMT Challenge
- 8 teams, 2 outperformed MT3. Best approaches: MoE + hierarchical TF attention + cross-dataset augmentation. [PROVEN]
- Challenge: [ai4musicians.org](https://ai4musicians.org/transcription/2025transcription.html)
- Results paper: [OpenReview](https://openreview.net/forum?id=NG187AZ71W)

---

## 2. Stem Separation as Preprocessing

**Recommendation:** Use HT-Demucs 6-stem (vocals, drums, bass, guitar, piano, other) before transcription. [EVIDENCED]

**Evidence for separation helping transcription:**
- YourMT3+ cross-stem augmentation: **+4.0pp** F1 on Slakh [PROVEN]
- Source sep + transcription pipeline demonstrated end-to-end ([arXiv:2412.06703](https://arxiv.org/abs/2412.06703)) [EVIDENCED]
- Demucs SDR on MUSDB HQ: **9.20 dB** [PROVEN]

**Evidence gap:** No published ablation comparing "Demucs→transcribe stems" vs. "transcribe mixture directly" on the same data. [PROVEN — gap exists]

**AI audio concern:** Suno's stem separation has "significant crossover and bleed" per audio engineering reports. Demucs on AI audio is untested. [SPECULATIVE — must be part of MVE]

---

## 3. The Expression Gap

### What AMT Can and Cannot Deliver Today

| Parameter | Current Best | Adequacy for MIDIForge |
|-----------|-------------|----------------------|
| Note onset/offset | F1 85-97% [PROVEN] | Sufficient |
| Velocity | ~80% F1 with DiffVel refinement [PROVEN] | Sufficient for most genres |
| Pitch bend | Basic Pitch: coarse, monophonic [PROVEN] | Insufficient for vocals/strings |
| Sustain pedal | Piano models only [PROVEN] | Sufficient for piano |
| CC/modulation/articulation | **Not supported by any model** [PROVEN] | Fatal gap for acoustic instruments |

### Key Expression Research

- **DiffVel** (2024): Diffusion-based velocity refinement, double-conditioned on audio + score. [Paper](https://www.researchgate.net/publication/396400325) [PROVEN — published results]
- **Score-Informed Transformer** (2025): +1M param module, SOTA velocity on SMD, cross-dataset generalization. [arXiv:2508.07757](https://arxiv.org/abs/2508.07757) [PROVEN]
- **ViolinDiff** (ICASSP 2025): F0 contour as pitch bend for violin synthesis. [GitHub](https://github.com/daewoung/ViolinDiff) [PROVEN — but synthesis direction, not transcription]

### Honest Assessment
For pop/electronic music rendered through synthesizers, notes + velocity is **probably adequate** for a useful producer tool. For acoustic instrument emulation (orchestra, jazz), the expression gap is likely fatal. [SPECULATIVE]

---

## 4. AI-Audio-Specific Challenges

### Known Issues [EVIDENCED]
1. **Compression artifacts**: Suno outputs 128-192 kbps MP3. Spectral smearing confuses pitch detection.
2. **Non-physical instruments**: AI doesn't respect physical constraints. Impossible sustain/attack patterns.
3. **Polyphonic density**: AI generators produce denser arrangements than typical human performance.
4. **Domain gap**: Models trained on MAESTRO/Slakh occupy a different data distribution than AI audio. Size of gap is unknown. [SPECULATIVE]

### Artifact Mitigation
- **Neural Analog**: MP3 upscaling, removes compression artifacts [EVIDENCED — commercial tool]
- **Demucs as preprocessor**: Isolation before transcription [EVIDENCED]
- **Domain adaptation**: Kwon et al. adversarial approach bridges synthetic→real gap [PROVEN on real audio; untested on AI audio]

---

## 5. Radical Ideas (Revised — Kill List Applied)

### KILLED: Idea 5.2 — "Use AI Generator's Internal Representations"
**Accepted kill.** Suno and Udio are closed-source. Open-source generators (MusicGen, Stable Audio) don't produce Suno-quality output. The methodology can't be developed on a proxy and transferred because the architectures differ fundamentally. Dead idea.

### SURVIVING IDEAS

#### Idea A: Fine-Tune on Suno MIDI Export as Noisy Ground Truth [EVIDENCED]

**DA critique:** "If Suno MIDI is garbage, everything collapses." **Response:** Correct. That's why this is gated on a quality assessment.

**2-week implementation plan:**
- **Days 1-3:** Generate 200 Suno songs across 5 genres (pop, rock, electronic, hip-hop, jazz). Export audio stems + MIDI from Suno Studio. Cost: ~$30 Suno Premier.
- **Days 4-7:** Run YourMT3+ zero-shot on 50 songs. Manually annotate 10 songs (ground truth). Compute F1 of: (a) YourMT3+ vs ground truth, (b) Suno MIDI vs ground truth, (c) Suno MIDI vs YourMT3+.
- **Days 8-10:** If Suno MIDI F1 > 70% (note onset), proceed to fine-tuning with noise-robust training (symmetric cross-entropy). If < 60%, abandon this idea.
- **Days 11-14:** Fine-tune YourMT3+ on 150 Suno audio-MIDI pairs. Evaluate on held-out 50. Compare to zero-shot baseline.

**Go/no-go gate:** Suno MIDI onset F1 must exceed 70% against manual annotation. Below this, noisy labels will poison the model.

**Evidence:** Kwon et al. achieved F1 0.57-0.77 with ZERO real labels using adversarial domain confusion. Noisy-but-real labels from Suno should be a stronger signal if quality is sufficient. [EVIDENCED — by analogy]

#### Idea B: Adversarial Domain Adaptation for AI Audio [EVIDENCED]

**DA rating:** REAL. **I agree — this is the most defensible idea.**

No labeled AI-audio data required. Pre-train on synthetic (Lakh MIDI rendered through VSTi), then apply 3-layer discriminator for domain confusion between VSTi audio and Suno audio.

**Evidence:**
- Kwon et al. (2024): F1 0.57-0.77 with zero real annotations [PROVEN]
- Cross-version consistency domain adaptation (ICASSP 2025): Teacher-student learning across domains [PROVEN]
- Zero-shot domain adaptation for AMT (ICASSP 2025): No target domain data required [PROVEN]

**Key risk:** Domain gap between VSTi renders and AI audio may be too large for adversarial alignment. VSTi audio is "clean synthetic" while AI audio is "dirty synthetic with artifacts." The discriminator might latch onto artifact features rather than musical features. [SPECULATIVE]

**2-week implementation plan:**
- **Days 1-4:** Render 500 Lakh MIDI files through Surge XT + sfizz. Collect 500 Suno audio clips (no labels needed).
- **Days 5-10:** Implement adversarial domain confusion on YourMT3+ encoder (Kwon et al. architecture: 3-layer FC discriminator, gradient reversal layer).
- **Days 11-14:** Evaluate domain-adapted model on 50 manually-annotated Suno songs vs. zero-shot baseline.

#### Idea C: Re-synthesis Feedback Loop [SPECULATIVE → DEFERRED]

**DA rating:** MAYBE. **I concede this is Phase 2 at earliest.** Non-differentiable VSTi rendering makes gradient-based optimization impractical. DDSP/SynthAX as differentiable proxies are "medium fidelity" (DA's own words). Deferred until core transcription quality is validated.

#### Idea D: Text Prompt Conditioning [EVIDENCED → STRETCH GOAL]

MidiCaps (168K MIDI+text pairs) provides training data. MIDI-LLaMA (2026) proves multimodal music LLMs work. But this adds significant architectural complexity to YourMT3+. Moved to stretch goal.

#### Idea E: Crowdsourced Correction [EVIDENCED]

**DA rating:** REAL. Standard active learning pipeline. Requires user base, which doesn't exist yet. Relevant only after MVP ships.

---

## 6. Datasets (Condensed)

| Dataset | Size | Use for MIDIForge | Quality |
|---------|------|-------------------|---------|
| **MAESTRO v3** | 200+ hrs piano | Pre-training, velocity ground truth | Gold standard [PROVEN] |
| **Slakh2100** | 145 hrs multi-inst | Multi-instrument pre-training | Perfect alignment (synthetic) [PROVEN] |
| **Lakh MIDI** | 176K MIDI files | Synthetic data generation via VSTi rendering | Variable quality [PROVEN] |
| **MidiCaps** | 168K MIDI+text | Text conditioning (stretch goal) | Automated captions [EVIDENCED] |
| **Suno exports** | To be created | Domain-specific fine-tuning | Unknown quality — must measure [SPECULATIVE] |

**Critical gap:** No paired (AI-audio, ground-truth-MIDI) dataset exists. Creating one via manual annotation of ~50-100 Suno songs is the minimum requirement for evaluation. [PROVEN — gap confirmed]

---

## 7. Feasibility Assessment (Revised — Scope Cut)

### Hard Gate: Week 1-2

Run the MVE (Section 10). If results are negative, pivot to codec-based approach. Do NOT proceed to Phase 1 without validating the core hypothesis.

### Phase 1: Validate & Baseline (Month 1-2, 2 people)

| Task | Effort | Risk | Gate |
|------|--------|------|------|
| Manually annotate 50 Suno songs as ground truth | 2 weeks | Low | — |
| Evaluate YourMT3+ zero-shot on Suno audio | 3 days | Low | If F1 < 50%, stop |
| Evaluate Demucs→per-stem YourMT3+ on same data | 3 days | Low | Compare to mixture |
| Quantify Suno MIDI export quality | 1 week | Medium | If F1 < 60%, kill Idea A |
| Implement adversarial domain adaptation (Idea B) | 3 weeks | Medium | Compare to zero-shot |

**Phase 1 deliverable:** Honest F1 numbers on AI audio. Go/no-go for Phase 2.

### Phase 2: Improve (Month 3-4, 2-3 people, contingent on Phase 1)

| Task | Effort | Risk | Prerequisite |
|------|--------|------|--------------|
| Fine-tune YourMT3+ on Suno data (if Idea A passes gate) | 3 weeks | Medium | Suno MIDI F1 > 70% |
| Integrate Score-Informed Transformer for velocity | 2 weeks | Low | Phase 1 baseline exists |
| Integrate Basic Pitch for pitch bend on vocal/string stems | 2 weeks | Low | Stem separation working |
| End-to-end pipeline + render through VSTi + A/B test | 2 weeks | Medium | All components working |

### Phase 3: Stretch Goals (Month 5-6, if Phase 2 succeeds)

- Text prompt conditioning
- CC estimation heuristics (instrument-specific rules, not ML)
- Re-synthesis feedback loop (only if differentiable proxy is viable)

### What's Realistically Achievable

**In 6 months with 3 people:** A pipeline producing multi-track MIDI with notes + velocity + basic pitch bend from AI-generated audio, benchmarked against manual annotation with known F1.

**Expected accuracy:** I refuse to give a number without measurement. The MVE will provide the first real datapoint. [HONEST]

---

## 8. Honest Weaknesses (Retained and Expanded)

### Fundamental Limits [PROVEN]

1. **Audio→MIDI is many-to-one.** Perfect transcription is theoretically impossible. Multiple MIDI configurations produce identical audio.
2. **AI audio was never generated from MIDI.** "Correct transcription" is philosophically ill-defined for waveforms that have no underlying symbolic representation.
3. **Expression is severely underdetermined.** Same spectrum, many possible (velocity, PB, CC) tuples.
4. **Polyphony ceiling.** YourMT3+ drops from 97% (solo piano) to 75% (multi-instrument). Dense AI mixes may push below 60%. [SPECULATIVE]

### Where It Will Likely Fail [SPECULATIVE]
- Dense EDM/electronic with no clear note boundaries
- Vocal transcription (vibrato, breath, timbre)
- Sound design elements (risers, sweeps, textural pads)
- Any genre where VSTi sounds worse than the AI generator

### Dependency Risks [PROVEN]
- Suno may change/remove MIDI export at any time (commercial feature)
- Suno/Udio model updates shift audio distribution, requiring re-training
- Demucs may underperform on AI-generated audio (untested)

---

## 9. RISK REGISTER

### Risk 1: Transcription F1 on AI Audio Is Too Low for Usable MIDI
- **Probability:** MEDIUM-HIGH (no evidence it will work; domain gap is real)
- **Impact:** FATAL (entire MIDI-based pipeline collapses)
- **Mitigation:** Run MVE in Week 1. If zero-shot F1 < 50% AND domain adaptation doesn't lift it above 65%, abandon MIDI path and recommend codec-based approach (Agent 4).
- **Detection:** Phase 1 baseline evaluation

### Risk 2: Suno MIDI Export Quality Is Insufficient for Fine-Tuning
- **Probability:** MEDIUM (Suno describes MIDI as "analyzing audio" → likely transcription, not ground truth)
- **Impact:** HIGH (kills Idea A, our best domain-adaptation strategy)
- **Mitigation:** Gate Idea A on Suno MIDI F1 > 70%. If below threshold, rely solely on adversarial domain adaptation (Idea B), which requires no labeled AI-audio data.
- **Detection:** Week 2 quality assessment

### Risk 3: VSTi Re-rendering Sounds Worse Than Original AI Audio
- **Probability:** MEDIUM-HIGH for acoustic genres, LOW for electronic
- **Impact:** FATAL for the project premise (even if transcription is perfect)
- **Mitigation:** Scope MIDIForge to genres where VSTi excels: electronic, synth-pop, hip-hop beats, EDM. Accept that acoustic/orchestral genres are out of scope for v1. Run A/B listening test in MVE.
- **Detection:** MVE human evaluation (Week 1)

---

## 10. MINIMUM VIABLE EXPERIMENT (1 Person, 1 Week)

### Goal
Test the core hypothesis: can AI audio → MIDI → VSTi produce audio that a human listener considers comparable to or better than the AI original?

### Protocol

**Day 1: Data Collection**
- Select 20 Suno songs: 5 electronic, 5 pop, 5 hip-hop, 5 rock
- Export full mix audio (MP3) from Suno
- Export Suno's own MIDI (where available) for comparison

**Day 2: Transcription**
- Run YourMT3+ (zero-shot, pre-trained weights from [github.com/mimbres/YourMT3](https://github.com/mimbres/YourMT3)) on each song
- Run HT-Demucs 6-stem separation → YourMT3+ on each separated stem
- Merge per-stem MIDI into multi-track MIDI
- Record F1 metrics (onset, onset+offset, onset+offset+velocity) against Suno MIDI as noisy reference

**Day 3: Rendering**
- Render MIDI through General MIDI soundfont (FluidSynth) — baseline
- Render MIDI through decent free VSTi (Surge XT for synths, sfizz+VSCO2 for acoustic) via DawDreamer — target quality
- Normalize loudness (LUFS) across all versions

**Day 4-5: Evaluation**
- Recruit 10 listeners (can be team members + friends, not experts needed for MVE)
- A/B test: "Which sounds more like a professional recording?" (forced choice)
  - Original Suno vs. GM soundfont render
  - Original Suno vs. VSTi render
  - For each of 20 songs = 400 total judgments
- Also rate: "How musically similar are A and B?" (1-5 scale)

**Day 6-7: Analysis**
- Compute preference rates by genre
- Compute inter-rater agreement (Fleiss' kappa)
- Identify failure modes (which genres, which instruments fail worst)

### Go/No-Go Criteria

| Metric | STOP | PROCEED (cautiously) | PROCEED (confidently) |
|--------|------|---------------------|----------------------|
| VSTi preferred over Suno | < 25% | 25-45% | > 45% |
| Musical similarity (mean) | < 2.0 | 2.0-3.0 | > 3.0 |
| Zero-shot note onset F1 (vs Suno MIDI) | < 40% | 40-65% | > 65% |

**If STOP:** Recommend pivot to codec-based approach. MIDI transcription is not viable for this use case.

**If PROCEED (cautiously):** Identify which genres/instruments work. Scope MIDIForge to those genres only. Invest in domain adaptation.

**If PROCEED (confidently):** Full Phase 1-2 plan as outlined in Section 7.

### Cost
- Suno Premier: $30
- Compute: 1 GPU-day for transcription, 1 CPU-day for rendering
- Human eval: $0 (internal team) or ~$100 (crowdsourced via Prolific)
- **Total: $30-$130 and 1 person-week**

---

## Revised Architecture (Simplified)

```
AI Audio (Suno/Udio)
    |
    v
[HT-Demucs 6-stem separation]
    |
    v
[Per-stem YourMT3+ transcription]  <-- domain-adapted via Idea B
    |                                    fine-tuned via Idea A (if gate passes)
    v
[Velocity refinement]  <-- Score-Informed Transformer
    |
    v
[Pitch bend]  <-- Basic Pitch on vocal/string stems only
    |
    v
[Multi-track MIDI output]
    |
    v
[VSTi rendering]  <-- Agent 3's pipeline
```

**Component count: 6** (down from 9). Audio enhancement, CC estimation, text conditioning, and re-synthesis verification are cut from v1.

---

## Key References (Condensed to Most Critical)

1. Chang et al. (2024). [YourMT3+](https://arxiv.org/abs/2407.04822) — SOTA multi-instrument AMT
2. Won et al. (2024). [MusicFM as Generic Booster](https://arxiv.org/abs/2411.01135) — Foundation model for music
3. Kwon et al. (2024). [Annotation-free AMT](https://arxiv.org/abs/2312.10402) — Domain adaptation without labels
4. Bittner et al. (2022). [Basic Pitch](https://github.com/spotify/basic-pitch) — Pitch bend detection
5. [Score-Informed Transformer](https://arxiv.org/abs/2508.07757) (2025) — Velocity refinement
6. Kim et al. (2025). [ViolinDiff](https://github.com/daewoung/ViolinDiff) — Pitch bend estimation
7. [2025 AMT Challenge](https://openreview.net/forum?id=NG187AZ71W) — Current competition results
8. Cross-Version Domain Adaptation (ICASSP 2025). [IEEE](https://ieeexplore.ieee.org/document/10889474/) — Unsupervised DA for transcription
9. Zero-Shot Domain Adaptation for AMT (ICASSP 2025). [IEEE](https://ieeexplore.ieee.org/iel8/10887540/10887541/10890396.pdf) — No target data needed
10. DiffVel (2024). [Velocity via diffusion](https://www.researchgate.net/publication/396400325)
