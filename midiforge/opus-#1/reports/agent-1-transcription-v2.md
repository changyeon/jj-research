# Agent 1: Transcription Scout — REVISED Report v2

**Responding to Devil's Advocate critique. Every claim marked: [PROVEN] [EVIDENCED] [SPECULATIVE] [ASPIRATIONAL]**

---

## Response to DA Critiques

### Critique 1: "+15-30 F1" stem separation estimate is fabricated precision
**CONCEDED.** The v1 report extrapolated across incomparable datasets (Slakh2100 vs RWC-Pop). I withdraw the specific range.

**Replacement claim [EVIDENCED]:** Stem separation helps transcription, but the magnitude is unquantified for AI audio. The Jointist framework (joint source separation + transcription) showed mutual benefit when trained together ([Jointist, 2022](https://arxiv.org/pdf/2206.10805)), and a recent end-to-end separation-then-transcription pipeline confirms the approach is standard practice ([arXiv:2412.06703](https://arxiv.org/abs/2412.06703)). But no ablation directly measures F1 delta on the same dataset with/without separation. **This is a gap our MVE should fill** (see Section 7).

### Critique 2: Idea A circular reasoning — Suno MIDI too noisy for ground truth
**PARTIALLY CONCEDED, DEFENDED WITH NUANCE.**

The DA is right that systematic errors (not random noise) are the real risk. Suno's MIDI has "incomplete chords, misaligned rhythms, oversimplified passages" — these are structured, not random. Standard confident learning assumes random label noise and won't fix systematic bias.

**Defense:** The strategy is not to use Suno MIDI as gospel truth. It's to use it for **domain adaptation** — bridging the spectral gap between Slakh/MAESTRO and Suno audio. Even imperfect labels teach the encoder what Suno audio *sounds like*. Concrete mitigation:

1. **Two-stage approach [EVIDENCED]:** First, use Suno audio for unsupervised domain adaptation (train encoder on Suno audio features, ignore labels). Second, fine-tune decoder with noisy labels + cleanlab filtering ([cleanlab](https://github.com/cleanlab/cleanlab) can detect ~35% of label errors even with imperfect models — Northcutt et al., 2021).
2. **Validation gate [SPECULATIVE]:** Before training, manually evaluate 100 Suno MIDI exports against careful human annotation. If note-level F1 of Suno MIDI vs human annotation is <40%, kill Idea A. If >60%, proceed with confidence. This takes ~1 week and costs ~$500.

**Revised feasibility: MEDIUM-HIGH** (downgraded from HIGH, contingent on validation gate).

### Critique 3: "Phantom harmonics" claim has no citation
**DEFENDED WITH NEW EVIDENCE [PROVEN].**

The ISMIR 2025 paper "A Fourier Explanation of AI-Music Artifacts" ([arXiv:2506.19108](https://arxiv.org/abs/2506.19108)) proves exactly this. Deconvolution modules in generative models produce **systematic frequency artifacts manifesting as small yet distinctive spectral peaks**. This is architecturally inherent (not a function of training data or weights), validated on both open-source models and **Suno/Udio specifically**, and detectable at >99% accuracy via Fourier analysis. The v1 term "phantom harmonics" was imprecise; the correct description is **architecturally-induced spectral peaks from deconvolution artifacts**.

### Critique 4: Performance estimates (85-90% F1 on Suno piano) have zero basis
**CONCEDED.** These were aspirational extrapolations from MAESTRO numbers. No one has benchmarked any transcription model on Suno audio.

**Replacement [SPECULATIVE]:** I can only bound the range:
- **Upper bound:** MAESTRO piano = 94.8 F1 (clean, in-domain). Suno piano will be lower due to domain gap + compression artifacts.
- **Lower bound:** RWC-Pop non-primary = <10% F1 (mixture, out-of-domain). Suno piano on separated stem should be far above this.
- **Honest range:** 60-85% F1 on Suno piano stem, heavily dependent on domain adaptation. **Must be measured, not estimated.**

### Critique 5: Budget underestimated
**PARTIALLY CONCEDED.** $10-20K/month was for compute alone. Total project cost including salaries was not in scope of the transcription report, but I should not have implied this was sufficient.

**Revised compute estimate [EVIDENCED]:**
- YourMT3+ training: 2x A100, 300K steps = 3-5 days. At $2/GPU-hr (Lambda, RunPod), ~$300-500 per training run. 10 experimental runs = **$3-5K total compute for transcription model work.**
- This is far cheaper than the DA assumes because we're **fine-tuning, not pretraining from scratch**. MusicFM weights are available on HuggingFace ([tky823/MusicFM](https://huggingface.co/tky823/MusicFM)) under the FMA-pretrained variant.

### Critique 6: Hidden dependency on Suno API
**CONCEDED AS REAL RISK.** Suno could change their API, pricing, or remove MIDI export. Mitigation:
1. Generate and cache the Suno corpus early (Month 1)
2. Design pipeline to also work with Udio, AI Music Gen, or any audio input
3. The transcription model itself has no Suno dependency — only the training data generation step does

### Critique 7: MusicFM weight availability
**RESOLVED [PROVEN].** MusicFM FMA-pretrained weights are publicly available on HuggingFace ([tky823/MusicFM](https://huggingface.co/tky823/MusicFM)) and via the official GitHub repo ([github.com/minzwon/musicfm](https://github.com/minzwon/musicfm)). The FMA model (8K hours, CC-licensed) is released; the larger 160K-hour model is not, but the FMA model is sufficient for fine-tuning.

---

## Response to Cross-Cutting Attacks

### The MIDI Bottleneck (Attack e)

The DA correctly identifies that MIDI loses expressive information (CC messages, articulations, polyphonic pitch bends). **I concede this is a fundamental limit.**

**But the DA overstates the problem.** The question isn't "can MIDI perfectly represent the original?" — it's "can MIDI+VSTi produce something *useful*?" The answer depends on the use case:

| Use Case | MIDI Fidelity Needed | Feasibility |
|----------|---------------------|-------------|
| Remixing / re-instrumentation | Notes + rough velocity | [EVIDENCED] Achievable now |
| Arrangement analysis / lead sheets | Notes + chords | [EVIDENCED] Achievable now |
| VSTi re-render matching original quality | Notes + velocity + bends + CCs + articulations | [ASPIRATIONAL] Partially achievable |
| Bit-perfect reconstruction | Everything | Impossible by definition |

**For MIDIForge's primary use case (enabling producers to modify AI-generated music), we need rows 1-2, not row 4.** The MIDI bottleneck is real but not fatal if we scope correctly.

### The <10% F1 Problem (Attack a + Section 8.4)

The <10% F1 for non-primary instruments in RWC-Pop applies to **mixture transcription without stem separation**. This is the worst-case scenario. The MIDIForge pipeline uses stem separation as Step 1, which makes this number misleading as a prediction of system performance.

**More relevant numbers [PROVEN]:**
- YourMT3+ on Slakh2100 (per-stem, multi-instrument): **74.84 F1**
- MusicFM + decoder on Slakh2100: **~83 F1**
- YourMT3+ on MAPS (piano, unseen domain): **87.73 F1**

The pipeline is: **separate first, then transcribe per-stem**. The <10% number reflects what happens without separation, which our system never does.

**Remaining risk [SPECULATIVE]:** Even with stem separation, AI-generated audio may produce lower-quality stems than real recordings. Suno's "instruments" are not cleanly separable because they never existed as separate sources. This needs empirical measurement.

### "Will Suno Just Fix This?" (Attack d)

**Partially valid.** But the DA misframes the competitive landscape. MIDIForge's value is not "make Suno sound better" — it's "give producers MIDI control over AI music." Even if Suno v10 sounds perfect, producers still can't:
- Change the chord progression
- Swap instruments
- Adjust individual note timing
- Import into their DAW as editable MIDI
- Use their own VSTi libraries

MIDI export from Suno is post-hoc transcription, not native MIDI generation. As long as AI generators produce audio (not MIDI), transcription has value. [EVIDENCED]

---

## Ideas: Kill List Response

### KILLED: Idea B (Access AI Generator Internals)
**Accepted.** Suno/Udio are closed-source. The open-source alternative angle is a different project. Removed.

### DEFENDED: Idea A (Fine-Tune on Suno MIDI) — 2-Week Implementation Plan

The DA rated this "MAYBE" contingent on validating Suno MIDI quality. Agreed. Here's the plan:

**Week 1: Validation**
- Day 1-2: Generate 200 Suno songs (diverse genres: pop, rock, jazz, classical, electronic)
- Day 2-3: Extract stems + MIDI for all 200
- Day 3-5: Manually annotate 50 songs with correct MIDI (2 annotators, ~30min/song = ~50 hours total)
- Day 5-7: Compute note-level F1 of Suno MIDI vs human annotation. **Decision gate: proceed if F1 > 50%.**

**Week 2: Domain Adaptation (if gate passed)**
- Day 1-2: Set up YourMT3+ fine-tuning pipeline, load MusicFM weights
- Day 2-3: Fine-tune on 150 remaining Suno songs (noisy labels), with cleanlab filtering
- Day 4-5: Evaluate on held-out 50 songs with human annotations
- Day 5-7: A/B comparison: baseline YourMT3+ vs fine-tuned on Suno audio

**Cost:** ~$500 (annotator time) + ~$300 (compute) + ~$200 (Suno credits) = **$1,000 total**
**Go/no-go deliverable:** Measured F1 improvement (or lack thereof) from domain adaptation

### SURVIVED: Ideas D, F, G (DA rated REAL)
Text-prompt conditioning (D), ensemble voting (F), curriculum learning (G) all rated REAL by DA. No changes needed.

### DEFENDED: Idea E (Iterative Refinement) — Scoped Down

DA rated MAYBE due to differentiable VSTi requirement. **Concede the gradient-based version is impractical.** Revised to black-box optimization:

1. Transcribe -> render -> compute CLAP embedding distance to original
2. Perturb MIDI (add/remove notes, adjust velocity/timing) using beam search
3. Re-render, re-score, keep improvements
4. This is expensive (~100 renders per song) but requires no differentiable rendering

**Revised feasibility: MEDIUM** (month 5-6 stretch goal, not core pipeline)

### DEFENDED: Idea C (Joint Transcription + Expression) — Scoped Down

DA rated MAYBE due to missing dataset. **Concede the full version is infeasible in 6 months.** Scoped to:
- Notes + velocity only (MAESTRO provides this data)
- Add pitch bend head for monophonic stems using F0 estimation (CREPE/pYIN provide pseudo-labels)
- Skip CC/articulation heads entirely

**Revised feasibility: MEDIUM** (useful increment, not a moonshot)

---

## Revised SOTA Summary

| Model | Multi-Inst F1 (Slakh) | Piano F1 (MAESTRO) | Status |
|-------|----------------------|-------------------|--------|
| MT3 | 62.0 [PROVEN] | 94.86 [PROVEN] | Baseline |
| YourMT3+ | 74.84 [PROVEN] | 94.80 [PROVEN] | Best open-source |
| MusicFM+decoder | ~83 [EVIDENCED] | N/R | Best reported |
| Basic Pitch | N/A (mono only) | N/A | Per-stem specialist |

**Best stem separators [PROVEN]:** BS-RoFormer SW (SOTA 6-stem, SDX'23 winner), HT-Demucs v4 (9.20 dB SDR)

**Expression research [EVIDENCED]:** Score-HPT (velocity SOTA, +1M params, [arXiv:2508.07757](https://arxiv.org/abs/2508.07757)), ViolinDiff (pitch bend, ICASSP 2025, [arXiv:2409.12477](https://arxiv.org/abs/2409.12477)), Joint dynamics estimation (MMoE, [arXiv:2510.18190](https://arxiv.org/html/2510.18190))

---

## Revised Expression Gap Table

| Dimension | Status | MIDIForge Plan | Confidence |
|-----------|--------|---------------|------------|
| Velocity | Score-HPT SOTA [PROVEN] | Integrate as post-processor | HIGH |
| Pitch bend (mono) | ViolinDiff F0->bend roll [PROVEN] | F0 extraction on separated stems | MEDIUM |
| Pitch bend (poly) | No solution exists | Skip for MVP | N/A |
| Sustain pedal | MAESTRO models detect [PROVEN] | Piano stems only | HIGH |
| Other CCs | No research [PROVEN gap] | Skip for MVP; use heuristics | LOW |
| Articulations | No transcription models [PROVEN gap] | Skip for MVP | N/A |

---

## AI-Audio Artifacts: Revised with Evidence

**Architecturally-induced spectral peaks [PROVEN]:** Deconvolution modules in AI music generators produce systematic frequency artifacts detectable via Fourier analysis. Validated on Suno and Udio. Detection accuracy >99%. ([arXiv:2506.19108](https://arxiv.org/abs/2506.19108), ISMIR 2025)

**Latent artifact detection [EVIDENCED]:** Spectral Attention Maps can localize subtle distortions in diffusion-generated audio using multi-resolution spectrograms. ([ResearchGate](https://www.researchgate.net/publication/397223627))

**Impact on transcription [SPECULATIVE]:** These spectral peaks likely confuse pitch detection by introducing spurious frequency content. No paper has measured transcription F1 degradation from AI artifacts specifically. **This is a gap.**

**Lossy compression [PROVEN]:** Suno exports MP3. This introduces quantization noise and high-frequency loss, degrading harmonic structure that transcription models rely on.

---

## RISK REGISTER

### Risk 1: Domain Gap is Insurmountable
**Probability: MEDIUM (30-40%) | Impact: CRITICAL**

If transcription models trained on MAESTRO/Slakh produce <40% F1 on Suno audio even after domain adaptation, no downstream component can recover.

**Mitigation:**
1. MVE (Section 7) measures this directly in Week 1
2. Curriculum learning (Idea G) bridges the gap gradually
3. Fallback: use Suno's own MIDI export + rule-based cleanup instead of model-based transcription

### Risk 2: Stem Separation Degrades AI Audio
**Probability: MEDIUM (25-35%) | Impact: HIGH**

AI audio doesn't have real "stems." BS-RoFormer may hallucinate separation boundaries, producing artifacts that make transcription harder, not easier.

**Mitigation:**
1. MVE compares: (a) transcribe mixture vs (b) separate then transcribe per-stem
2. If (a) > (b), skip separation for AI audio and use mixture-mode transcription
3. Compare Suno's own 12-stem export (which may be higher quality than third-party separation)

### Risk 3: Pop/Rock Genre Failure
**Probability: HIGH (50-60%) | Impact: MEDIUM**

All SOTA benchmarks are classical/jazz. Pop/rock has: dense mixes, heavily processed sounds, non-standard timbres. YourMT3+ has never been validated on these genres.

**Mitigation:**
1. MVE includes pop/rock Suno songs specifically
2. Genre-conditional pipeline: route classical to YourMT3+, route pop vocals to Basic Pitch, route drums to dedicated drum transcription
3. Honest product scoping: if pop fails, launch for piano/classical/jazz first

---

## MINIMUM VIABLE EXPERIMENT (MVE)

**Goal:** Measure whether the transcription->VSTi pipeline produces usable output from Suno audio.
**Resources:** 1 person, 1 week, <$500.

### Day 1-2: Generate & Baseline
- Generate 20 Suno songs: 5 piano solo, 5 vocal+accompaniment, 5 pop/rock band, 5 electronic
- Export Suno's 12-stem WAV + MIDI for each
- Run off-the-shelf YourMT3+ on each song (both full mix and per-stem)
- **Measure:** Compare YourMT3+ output MIDI vs Suno's own MIDI export (which is better?)

### Day 3-4: Separation Comparison
- Run BS-RoFormer on each song's full mix audio
- Transcribe BS-RoFormer stems with YourMT3+
- Transcribe Suno's own stems with YourMT3+
- **Measure:** Which separation approach produces better transcription? (Manual inspection of 20 songs, note-level spot-check on 5)

### Day 5: Human Annotation (subset)
- Manually annotate 5 songs (1 per genre category) with correct MIDI
- Compute note-level F1 for: (a) Suno MIDI export, (b) YourMT3+ on mix, (c) YourMT3+ on BS-RoFormer stems, (d) YourMT3+ on Suno stems
- **This is the critical number.** If best F1 < 40%, reconsider the entire approach.

### Day 6: VSTi Re-render
- Take the best MIDI output for each song
- Render through Surge XT + VSCO2 CE with reasonable presets
- Blind A/B test (self + 2-3 colleagues): Suno original vs VSTi re-render
- **Measure:** Is the re-render "usable" (not "identical" — just "would a producer work with this")?

### Day 7: Write-up
- Document all F1 scores, qualitative observations, failure modes
- **Go/no-go recommendation** for the full project

### Decision Matrix

| MVE Outcome | Action |
|-------------|--------|
| Best F1 > 70%, re-render usable | Full speed ahead |
| Best F1 50-70%, re-render has issues | Proceed with domain adaptation focus |
| Best F1 40-50%, re-render poor | Pivot: use Suno MIDI + cleanup only |
| Best F1 < 40%, re-render unusable | Kill transcription-based approach entirely |

---

## Hard Questions — Answers

**DA Q1: Has anyone listened to YourMT3+ on a Suno song?**
Not that I can find in published literature. **This must be the first thing we do.** (See MVE Day 1-2.)

**DA Q2: What is actual F1 of YourMT3+ on Suno audio?**
Unknown. No benchmark exists. MVE Day 5 produces this number for 5 songs.

**DA Q9: Plan for systematic transcription errors?**
Genre-conditional routing + ensemble voting (Idea F). If YourMT3+ consistently drops bass, use Basic Pitch on the bass stem. If it confuses guitar/synth, use the text prompt to disambiguate (Idea D). **Systematic errors are detectable and correctable per-instrument** if we use stem separation + specialized models. [SPECULATIVE but architecturally sound]

**DA Q5: What happens when Suno v6 launches?**
MIDIForge's value is MIDI editability, not audio quality improvement. Even perfect Suno audio isn't editable MIDI. This value proposition survives generator improvements. [EVIDENCED — Suno's own blog describes MIDI export as a separate feature from audio generation]

---

## Revised Feasibility (Honest)

### What's achievable in 6 months [EVIDENCED]:
- Stem separation -> per-stem transcription -> raw MIDI (notes + velocity)
- Domain-adapted model for Suno audio (if Idea A validation passes)
- Text-prompt conditioning for instrument priors
- Piano pedal detection, monophonic pitch bend extraction

### What's a stretch [SPECULATIVE]:
- Polyphonic pitch bends
- Iterative refinement loop
- CC message estimation

### What's not achievable [HONEST]:
- Articulation recovery
- Full expression-matched VSTi re-rendering indistinguishable from original
- Real-time processing

---

## Revised Recommendations (Prioritized)

1. **Run the MVE immediately** — all other decisions depend on empirical transcription quality [WEEK 1]
2. **BS-RoFormer + YourMT3+ per-stem** as baseline pipeline [PROVEN components]
3. **Validate Suno MIDI quality** before committing to Idea A [WEEK 2]
4. **Text-prompt conditioning** for instrument disambiguation [LOW RISK, HIGH PAYOFF]
5. **Ensemble voting** across models per stem type [NO TRAINING REQUIRED]
6. **Score-informed velocity refinement** post-transcription [PROVEN, 1M params]
7. **Scope product to "editable MIDI from AI music"** not "studio-quality re-render"
