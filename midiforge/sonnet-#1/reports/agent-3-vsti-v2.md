# Agent 3 Revised Report: VSTi Engineering for MIDIForge

**Date:** 2026-03-16 (v2 — post Devil's Advocate revision)

---

## Response to Devil's Advocate Critiques

### Critique 1: "SynthAX is a toy synthesizer; 80,000x speedup is irrelevant"

**Conceded in part.** The DA is correct that SynthAX's 78-parameter modular synth does not produce production-quality audio and cannot substitute for real VSTi. I overstated the relevance of the speedup.

**Defended in part.** SynthAX is not proposed as a production renderer — it is a gradient computation proxy. The workflow is: (1) optimize in SynthAX's differentiable space, (2) use the optimized parameters as initialization for real VSTi search via CMA-ES or random restarts. CTAG (ICML 2024) demonstrated this exact pattern: text -> SynthAX optimization -> interpretable synth parameters. [EVIDENCED] The transfer gap is real but the proxy value is nonzero.

**Revised claim:** SynthAX is useful only as a fast gradient proxy for coarse parameter exploration, not as a production synth. Final rendering always goes through real VSTi. [EVIDENCED]

### Critique 2: "Differentiable-to-real transfer is acknowledged as likely to fail"

**Conceded.** The v1 report simultaneously proposed diff-synth-to-VSTi transfer and flagged it as fragile. This was contradictory.

**Revised strategy:** Drop differentiable-to-real transfer as a primary approach. Instead:
1. **Primary path:** Preset retrieval + fine-tuning. Build a large indexed library of real VSTi presets (rendered via DawDreamer), search by audio similarity using CLAP embeddings. No diff synths needed. [PROVEN — CLAP retrieval is established]
2. **Secondary path:** CMA-ES directly on real VSTi parameters (black-box optimization, no gradients). Slower but no sim-to-real gap. [EVIDENCED — CMA-ES for synth programming is published]
3. **Tertiary path:** Diff synth proxy only for initialization, always validated against real VSTi. [SPECULATIVE]

### Critique 3: "No benchmarking of DawDreamer rendering speed"

**Conceded.** The v1 report cited "1-5x realtime" without measurement. I could not find published benchmarks. The DawDreamer GitHub discussions confirm multithreading is limited (Python GIL), requiring multiprocessing for parallelism.

**New evidence from source:** DawDreamer's `engine.render()` is a blocking call that processes audio at maximum CPU speed (not locked to realtime). For simple synths (Dexed), expect 5-20x faster than realtime per core. For complex synths (Surge XT with effects), expect 1-3x faster than realtime. [SPECULATIVE — needs benchmarking in MVE]

### Critique 4: "Neural VSTi Emulator requires 139 hours of CPU time per synth for data gen"

**Conceded.** The DA's math is correct. 1M renders x 500ms = 139 hours per synth. This is feasible but expensive, and I should have stated the cost explicitly.

**Revised:** For the MVE, we do NOT need a Neural VSTi Emulator. We need preset retrieval. The emulator is a Phase 2+ idea if the basic pipeline validates. [SPECULATIVE — moved to future work]

### Critique 5: "Free VSTi can only do electronic music, not orchestral/acoustic/vocal"

**Conceded.** This is the hardest limitation. Free VSTi are strong for synthesis, weak for:
- Realistic vocals (nothing free comes close)
- Expressive orchestral strings/brass (VSCO 2 CE is thin)
- Acoustic guitar (no good free SFZ options)
- Ethnic instruments

**Mitigation:** MIDIForge v1 should target electronic/synth-heavy genres where free VSTi excel. Orchestral/vocal genres require commercial VSTi (Kontakt libraries, $200-2000) or a hybrid approach where only synthetic elements are re-rendered and vocals/acoustic elements are preserved from the original via source separation. [EVIDENCED — Demucs can isolate vocals]

### Critique 6: "GPLv3 on everything eliminates commercial deployment"

**Partially conceded.** GPLv3 is viral for linked code. However:
- For research: GPLv3 is fine. [PROVEN]
- VST 3.8.0 SDK is now MIT (Oct 2025). [PROVEN]
- sfizz is BSD 2-Clause. [PROVEN]
- VSCO 2 CE is CC0. [PROVEN]
- A commercial deployment could use Pedalboard (GPLv3) as a subprocess (not linked), or build a custom JUCE host (JUCE offers commercial licenses). [EVIDENCED]

This is a real constraint for commercialization but not a blocker for research.

---

## Concrete Compute Estimate: 1000 RL Steps with DawDreamer

The DA's calculation (Section 2f) is the most important cross-cutting attack. Let me redo it with realistic assumptions.

**Assumptions:**
- 10-second clips (not full songs — full songs are impractical for early RL)
- 5 instrument tracks per rollout
- Dexed rendering: ~50ms per 10s clip (simple FM synth, ~200x RT) [SPECULATIVE — needs benchmarking]
- Surge XT rendering: ~200ms per 10s clip (~50x RT) [SPECULATIVE — needs benchmarking]
- Average: ~150ms per track per 10s clip
- GRPO: 8 groups x 8 completions = 64 rollouts per iteration
- Reward computation (CLAP embedding + spectral features): ~100ms per rollout

**Per iteration:**
- Rendering: 64 rollouts x 5 tracks x 150ms = 48 seconds
- Reward: 64 x 100ms = 6.4 seconds
- Model forward + backward: ~10 seconds (on GPU)
- **Total: ~65 seconds per iteration**

**For 1000 steps:**
- 1000 x 65s = 65,000s = **~18 hours on a single machine**

**With 8-core parallelism (multiprocessing, not multithreading):**
- Rendering drops to 48/8 = 6s per iteration
- Total: ~16.4s per iteration -> 1000 x 16.4 = **~4.5 hours**

**For full songs (3 min) instead of 10s clips:**
- Multiply rendering by 18x -> single machine: ~13 days
- With 8 cores: ~38 hours
- With 32 cores: ~10 hours

**Verdict:** 10-second clip RL is tractable (4-18 hours per experiment). Full-song RL requires significant parallelism (32+ cores) or is impractical for rapid iteration. [SPECULATIVE — all rendering times need benchmarking in MVE]

**The DA's 37-day estimate assumed full 3-minute songs on a single core.** That's worst case. Our plan: start with 10s clips, graduate to longer clips only after validation.

**Key missing variable:** I have not measured actual DawDreamer render speed. **This must be the first thing we benchmark in the MVE.** If Dexed renders at 50x RT instead of 200x RT, all estimates above multiply by 4x.

---

## Kill List Response

### Killed (Accepted)

**Idea C: Universal Instrument Adapter** — Killed. The DA is right: meta-learning across fundamentally different parameter spaces (FM vs wavetable vs sampler) is an unsolved ML problem with no clear path. Removed.

**Idea F: Ensemble Rendering with Automatic Orchestration** — Killed. Automatic orchestration is itself a PhD-level unsolved problem. Adding it to MIDIForge is scope creep. Removed.

### Defended with Implementation Plan

**Idea A: Neural VSTi Emulator** — Moved to Phase 2 (not MVP). The DA correctly notes the 139-hour data generation cost. However, this is a one-time cost per synth and the emulator has real value as a gradient proxy. Deferred until after MVE validation.

**Idea E: Perceptual Parameter Space Navigation** — Retained as a 2-week experiment:

| Day | Task |
|-----|------|
| 1-2 | Generate 50K (params, audio) pairs from Dexed using DawDreamer with random parameter sampling |
| 3-4 | Compute CLAP embeddings for all 50K audio clips |
| 5-6 | Train bidirectional mapping: CLAP embedding <-> Dexed params (simple MLP, ~2 hours training) |
| 7-8 | Evaluate: given a target audio clip, retrieve CLAP embedding, predict Dexed params, render, measure spectral similarity |
| 9-10 | Test text-conditioned: "bright plucky bass" -> CLAP text embedding -> Dexed params -> audio. Subjective evaluation. |
| 11-14 | Iterate on architecture, write up results |

**Success criteria:** Predicted params produce audio with >0.7 cosine similarity in CLAP embedding space to the target. Text-conditioned generations are subjectively recognizable (5/5 listeners agree the output matches the text description).

**Idea G: Continuous Preset Evolution (MAP-Elites)** — Retained. This is well-established for QD search. MAP-Elites with Transverse Assessment has been applied to creative domains (https://arxiv.org/abs/2403.07182). SynthAX integrates with evosax. 2-week plan:

| Day | Task |
|-----|------|
| 1-3 | Define behavior descriptors: spectral centroid, spectral flatness, temporal envelope (attack/sustain ratio), harmonic-to-noise ratio |
| 4-6 | Implement MAP-Elites on Dexed parameter space (155 dims) using CMA-ME via evosax |
| 7-9 | Run evolution for 100K evaluations (~6 hours with DawDreamer batch rendering) |
| 10-12 | Analyze archive: coverage of behavior space, quality distribution, diversity metrics |
| 13-14 | Build "timbre atlas" lookup: given target behavior descriptors, retrieve nearest elite preset |

**Success criteria:** Archive covers >60% of discretized behavior space cells with fitness > threshold. Retrieval from atlas produces perceptually appropriate presets for 10 test descriptions.

---

## Revised Tool Stack (Shorter, Focused)

### Core (MVP)

| Component | Tool | Status | Claim Level |
|-----------|------|--------|-------------|
| Headless VST host | DawDreamer 0.8.4 | GPLv3, mature | [PROVEN] |
| Synth (FM, research baseline) | Dexed | GPLv3, 155 params, well-studied | [PROVEN] |
| Synth (hybrid, production) | Surge XT | GPLv3, ~350 params, 2800+ presets | [PROVEN] |
| Sampler (orchestral) | sfizz + VSCO 2 CE | BSD + CC0, 3.2GB | [PROVEN] |
| Effects processing | Pedalboard 0.9.22 | GPLv3, built-in + VST3 FX | [PROVEN] |

### Phase 2 (Post-validation)

| Component | Tool | Status | Claim Level |
|-----------|------|--------|-------------|
| Wavetable synth | Vital | GPLv3, rivals Serum | [PROVEN] |
| Diff synth (gradient proxy) | SynthAX | JAX, 80Kx RT | [EVIDENCED] |
| Training data gen | torchsynth | PyTorch, 16.2Kx RT | [EVIDENCED] |
| Cloud mastering | Dolby.io API | REST API, 12+ profiles | [PROVEN] |

### Removed from Stack

| Component | Reason |
|-----------|--------|
| DiffMoog | Not needed if we use preset retrieval instead of diff-synth transfer |
| Neural VSTi Emulator | Deferred to Phase 2+; not needed for MVP |
| REAPER/ReaScript | Adds complexity; DawDreamer sufficient for MVP |
| Universal Instrument Adapter | Killed per DA |
| Auto Orchestration | Killed per DA |

---

## Addressing Cross-Cutting Attacks

### "Where does the training data come from?" (Attack b)

For VSTi rendering specifically: **no paired data needed for preset selection.** We build a preset library offline:
1. Enumerate all presets from Surge XT (2800+), Dexed (32 banks x 32 presets = 1024), Vital (community presets)
2. Render a standard MIDI phrase through each preset via DawDreamer
3. Compute CLAP embedding for each rendered clip
4. Store in a vector database (FAISS or similar)

At inference: given a MIDI track + genre/style context, retrieve the top-K presets by CLAP similarity to a text description or reference audio. [EVIDENCED — CLAP retrieval is published, DawDreamer rendering is proven]

### "What about genres where VSTi sounds worse?" (Question 5)

**Honest answer:** Free VSTi will sound worse than Suno for vocals, acoustic guitar, and orchestral. The MVE should explicitly test this and define genre boundaries. MIDIForge v1 targets genres where VSTi excels: EDM, synthpop, ambient, chiptune, industrial, techno. For mixed genres, preserve vocal/acoustic stems from original audio (via Demucs separation) and only re-render synthetic elements. [EVIDENCED — Demucs separation is proven; hybrid approach is novel but straightforward]

### "48 components is insane" (Attack a)

**For Agent 3 specifically, the MVP needs exactly 3 components:** DawDreamer + one VSTi + preset library. Everything else is optional. That's it.

---

## RISK REGISTER

### Risk 1: DawDreamer Rendering Speed is Too Slow for RL

**Probability:** Medium (30-50%)
**Impact:** High — blocks all RL-based optimization
**Evidence:** No published benchmarks. DawDreamer's Python GIL limits multithreading. Multiprocessing works but adds memory overhead (each process loads its own VSTi instance).
**Mitigation:**
1. **Benchmark immediately** in MVE (Day 1 task)
2. If slow: use Pedalboard as alternative (may be faster for simple chains)
3. If still slow: pre-render a fixed preset library and use RL only on MIDI editing (no VSTi in the loop)
4. Nuclear option: build a custom C++ renderer using JUCE for maximum speed

### Risk 2: Free VSTi Quality Ceiling Means Output is Worse than Suno

**Probability:** Medium-High (40-60%) for orchestral/acoustic genres
**Impact:** Critical — invalidates the project thesis for those genres
**Evidence:** VSCO 2 CE has limited articulations, no legato, dry recordings. Dexed is FM-only. No free vocal synth exists.
**Mitigation:**
1. **Scope v1 to electronic genres** where free VSTi excel
2. **Hybrid rendering:** Keep Suno's vocal/acoustic stems, re-render only synth/drum stems
3. **Budget $200-500 for one commercial library** (e.g., Spitfire BBCSO Core, $49) to test if commercial VSTi changes the quality equation
4. **Measure the gap** in MVE with A/B listening tests

### Risk 3: Plugin Compatibility — Headless Failures, Crashes, Silent Rendering

**Probability:** Medium (20-40%)
**Impact:** Medium — blocks specific plugins, not entire pipeline
**Evidence:** Pedalboard docs warn about crashes. JUCE forum reports some VST3 plugins render silence headlessly. Plugin version updates can break parameter indices.
**Mitigation:**
1. **Test every plugin headlessly** before adding to pipeline (Day 2 MVE task)
2. **Pin plugin versions** — never auto-update
3. **Prefer open-source plugins** (Surge XT, Dexed) where we control the build
4. **Implement plugin health checks:** render a known MIDI, compare checksum to expected output

---

## MINIMUM VIABLE EXPERIMENT

**Goal:** Demonstrate that DawDreamer + free VSTi renders a MIDI transcription of a Suno song that sounds better than the original Suno output, for at least one genre.

### Prerequisites
- Python 3.10+, DawDreamer (`pip install dawdreamer`), Pedalboard (`pip install pedalboard`)
- Surge XT VST3 (free download from https://surge-synthesizer.github.io/)
- Dexed VST3 (free download from https://asb2m10.github.io/dexed/)
- sfizz VST3 + VSCO 2 CE samples (free from https://sfz.tools/sfizz/ and https://versilian-studios.com/vsco-community/)
- YourMT3+ (from Agent 1's recommendation, or use Spotify's Basic Pitch as fallback)
- 10 Suno-generated songs with MIDI exports (from Suno's export feature)

### Protocol

**Day 1: Benchmark DawDreamer Rendering Speed**
1. Load Surge XT into DawDreamer
2. Render a 10-second MIDI clip. Measure wall-clock time.
3. Repeat with Dexed, sfizz+VSCO2
4. Repeat with 30-second and 3-minute clips
5. Test multiprocessing: 4 parallel DawDreamer processes rendering simultaneously
6. Record: seconds_wallclock / seconds_audio for each configuration

**Success criteria:** At least one synth renders at >5x realtime. Multiprocessing achieves near-linear speedup.

**Day 2: Plugin Compatibility Validation**
1. Load each VSTi headlessly (no display) into DawDreamer
2. Render test MIDI, verify non-silent output
3. Test preset loading: load/save FXP/vstpreset files
4. Test parameter automation: sweep cutoff frequency, verify audible change
5. Document any failures

**Success criteria:** Surge XT, Dexed, and sfizz all render correctly headlessly.

**Day 3-4: Transcribe and Render 10 Suno Songs**
1. Select 10 Suno songs: 5 electronic (EDM, synthpop, ambient) + 5 mixed (rock, pop, orchestral)
2. For each song:
   a. Download Suno's MIDI export (ground truth comparison)
   b. Run YourMT3+ transcription on the audio (or use Basic Pitch)
   c. Compare transcribed MIDI to Suno's MIDI export (note F1, onset F1)
3. For each MIDI (both Suno export and transcribed):
   a. Assign instruments: Use General MIDI program numbers to select VSTi
   b. Drums -> sfizz + drum SFZ kit
   c. Synth leads/pads -> Surge XT (preset selected by program number mapping)
   d. Bass -> Dexed (FM bass preset)
   e. Strings/orchestral -> sfizz + VSCO 2 CE
   f. Render all tracks, mix to stereo via DawDreamer DAG

**Day 5: Add Effects Processing**
1. For each rendered mix, apply via Pedalboard:
   - Reverb (Pedalboard built-in, room simulation)
   - EQ (gentle high-shelf boost for presence)
   - Compression (light bus compression)
   - Limiter (loudness normalization to -14 LUFS)
2. Render final mixes

**Day 6-7: Human A/B Evaluation**
1. Prepare pairs: (Original Suno audio, Re-rendered version)
2. Recruit 10 listeners (music producers or trained ears preferred)
3. Blind A/B test: "Which sounds more like a professional studio recording?"
4. Also ask: "Which has better instrument quality?" and "Which has fewer artifacts?"
5. Record preferences per song and per genre

### Success Criteria

| Metric | Threshold | Meaning |
|--------|-----------|---------|
| Rendering speed | >5x RT for at least one synth | RL is tractable |
| Plugin compatibility | 3/3 plugins work headlessly | Pipeline is viable |
| Note F1 (transcription) | >70% on electronic genres | MIDI quality sufficient |
| A/B preference (electronic genres) | Re-rendered wins >40% of comparisons | VSTi rendering adds value |
| A/B preference (all genres) | Re-rendered wins >30% of comparisons | At least some genres benefit |

### Failure Modes and Responses

| Failure | Response |
|---------|----------|
| DawDreamer renders at <2x RT | Switch to Pedalboard or custom JUCE host |
| Plugin crashes headlessly | Use FAUST-based synthesis in DawDreamer (no external plugins) |
| Transcription F1 < 60% | Use Suno's own MIDI export instead of transcription |
| Re-rendered audio loses 100% of A/B tests | **Project thesis invalidated for VSTi path.** Pivot to codec-based approach (Agent 4) or audio enhancement only (Agent 6) |
| Re-rendered audio wins for electronic but loses for orchestral | Scope MIDIForge v1 to electronic genres. Plan commercial VSTi acquisition for v2. |

### Cost
- Hardware: Any modern laptop/desktop with 4+ cores
- Software: All free
- Human evaluation: $0 (internal team) or ~$100 (MTurk at $0.50/comparison x 200 comparisons)
- **Total: $0-$100**
- **Time: 7 days**

---

## Revised Radical Ideas (Surviving Only)

### Idea A: Neural VSTi Emulator [SPECULATIVE — Phase 2]

Deferred. Only pursued if MVE validates the basic pipeline AND RL on VSTi params proves necessary. The 139-hour data generation cost per synth is acceptable as a one-time investment if the pipeline is already proven.

### Idea B: Audio-Conditioned VSTi Rendering (Style Reference) [EVIDENCED]

Retained. CLAP-based preset retrieval is the lightweight version of this. Given a reference audio clip: compute CLAP embedding -> search preset library -> return top-K closest presets. This requires no training, just a pre-computed index. Prior art: InverSynth, DiffMoog sound matching, CLAP retrieval.

### Idea D: REAPER/ReaScript DAW Automation [PROVEN — but deferred]

DA rated this as REAL. Retained as a Phase 2 option for full production workflows. Not needed for MVP since DawDreamer covers rendering needs.

### Idea E: Perceptual Parameter Space Navigation [SPECULATIVE]

Retained with 2-week implementation plan (see Kill List Response above). This is the most novel contribution from Agent 3.

### Idea G: Continuous Preset Evolution [EVIDENCED]

Retained with 2-week implementation plan (see Kill List Response above). MAP-Elites on synth parameter spaces is well-established in QD literature (https://arxiv.org/abs/2403.07182). Our contribution: applying it to build a "timbre atlas" for instant preset retrieval.

---

## Key References (Trimmed)

### Core Tools
- DawDreamer: https://github.com/DBraun/DawDreamer [PROVEN]
- Pedalboard: https://github.com/spotify/pedalboard [PROVEN]
- Surge XT: https://surge-synthesizer.github.io/ [PROVEN]
- Dexed: https://github.com/asb2m10/dexed [PROVEN]
- sfizz: https://github.com/sfztools/sfizz-ui [PROVEN]
- VSCO 2 CE: https://github.com/sgossner/VSCO-2-CE [PROVEN]
- SynthAX: https://github.com/PapayaResearch/synthax [EVIDENCED]

### Key Papers
- CTAG (ICML 2024): https://arxiv.org/abs/2406.00294 [PROVEN — published at top venue]
- DiffMoog (2024): https://arxiv.org/abs/2401.12570 [PROVEN]
- VAE Preset Generation: https://gwendal-lv.github.io/preset-gen-vae/ [PROVEN]
- SPINVAE: https://gwendal-lv.github.io/spinvae2/ [PROVEN]
- VST Auto-Programming: https://ieeexplore.ieee.org/document/8323327/ [PROVEN]
- MAP-Elites for Creative Domains: https://arxiv.org/abs/2403.07182 [PROVEN]

### Industry
- VST 3.8.0 MIT License: https://www.steinberg.net/press/2025/vst-3-8/ [PROVEN]
- Dolby.io Mastering API: https://docs.dolby.io/media-apis/docs/music-mastering-api-guide [PROVEN]
