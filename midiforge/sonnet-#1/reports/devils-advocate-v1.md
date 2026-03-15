# MIDIForge Devil's Advocate Report v1

**Date:** 2026-03-16
**Role:** Devil's Advocate — Ruthless, Specific, Intellectually Honest

---

## 1. Per-Agent Critiques

---

### Agent 1: Transcription Scout

**WEAKEST CLAIM:**
> "Expected accuracy: Note onset F1 of **80-90%** on AI-generated music (vs. ~75% for zero-shot MT3 on real-world multi-instrument)"

This number is pulled from thin air. There is **zero evidence** that fine-tuning YourMT3+ on noisy Suno MIDI labels will reach 80-90% F1 on AI-generated audio. The cited annotation-free approach (Kwon et al., 2024) achieved only **57% F1 on Slakh mixtures** — that's the closest comparable benchmark. The jump from 57% to 80-90% is a 40-58% relative improvement with no justification beyond hope.

**CIRCULAR REASONING:**
The report recommends fine-tuning on Suno's MIDI export as "noisy ground truth" (Section 5.1), then uses the quality of that fine-tuned model as a foundation for the entire pipeline. But it simultaneously admits: "Suno's MIDI export quality is unknown and likely varies by instrument. Need to quantify noise level first." If the MIDI export is garbage, the entire pipeline collapses. The plan depends on the quality of something it hasn't measured.

**MISSING EVIDENCE:**
- No actual evaluation of YourMT3+ on Suno/Udio audio. The report recommends this as Phase 1 (Week 1) but doesn't have baseline numbers.
- "Separation is almost certainly beneficial for AI-generated music" — no citation for AI-generated music specifically. All separation numbers are on MUSDB (real recordings).
- No quantification of the "domain gap" between AI audio and real recordings for transcription models.

**FEASIBILITY:**
The Phase 1-3 timeline (6 months) requires: setting up YourMT3+ infrastructure, building a Suno data pipeline, fine-tuning with noise-robust training, implementing adversarial domain adaptation, adding text prompt conditioning, integrating DiffVel velocity refinement, implementing pitch bend estimation, building a re-synthesis feedback loop, implementing CC estimation heuristics, end-to-end integration, and user evaluation. That's **12 distinct engineering tasks** for 3-5 people in 6 months. The re-synthesis feedback loop alone is marked "4 weeks, HIGH risk" — this is a research problem, not an engineering task.

**HIDDEN DEPENDENCIES:**
- Depends on Suno continuing to offer MIDI export (a commercial feature that could change or disappear).
- Depends on Suno's MIDI being at least moderately accurate (unverified).
- Depends on Demucs working well on AI-generated audio (tested only on real recordings).

**GRADE: B-** — Solid literature review, but the feasibility assessment is optimistic to the point of misleading. The "expected accuracy" claim needs to be flagged as speculative.

---

### Agent 2: RL Strategy

**WEAKEST CLAIM:**
> "Recommendation for MIDIForge: DPO bootstrap → online GRPO for MIDI editing. SAC or CMA-ES for VSTi parameters."

This sounds clean, but it stitches together approaches that have never been combined. SMART (the only proven RL-for-symbolic-music system) works on **piano only, with a soundfont, on 10-second clips**. MIDIForge requires multi-instrument, with VSTi rendering, on full songs. Every axis of generalization is untested.

**CIRCULAR REASONING:**
Section 7.5 proposes "Constitutional AI for Music Quality Principles" where "An LLM evaluator scores generated music against each principle. The RL reward is the aggregate constitutional score." But Section 9.1 admits: "All RL approaches are bounded by reward model quality. Current audio aesthetic models... capture only a fraction of what makes music 'good.'" So the proposed reward model is acknowledged as insufficient in the same document that proposes using it.

**MISSING EVIDENCE:**
- The compute estimates (Section 8.2) are based on SMART's single-GPU, single-instrument setup. No evidence that multi-instrument, multi-VSTi rendering scales linearly. The "200-600 A100-hours" estimate is a guess.
- "SynthRL's cross-domain capability suggests [transfer learning between synths] is viable" — SynthRL demonstrated cross-domain for simple synth sounds, not professional VSTi with 350+ parameters.
- The hierarchical multi-agent architecture (Section 6.3) has **zero citations of a working system** at this scale for music. The cited multi-agent paper uses "growing hierarchical self-organizing maps + RNNs" — a completely different approach.

**FEASIBILITY:**
The proposed hierarchical RL system (3 levels of agents, each needing separate training, then joint fine-tuning) is a multi-year research agenda, not a 6-month project. SMART took months to train on **piano alone with a simple soundfont**. Scaling to the proposed system would require 10x the team and 10x the timeline.

**HIDDEN DEPENDENCIES:**
- The entire RL pipeline depends on the reward signal quality (Agent 5). If the reward is near-random (FAD tau=0.14), RL training will produce garbage.
- Depends on the VSTi rendering bottleneck being solvable (Agent 3). If rendering is too slow, RL is impractical.
- The hierarchical multi-agent system depends on all three levels working independently before joint training — a cascading dependency chain where any failure kills the whole system.

**GRADE: B** — Thorough literature survey and honest about weaknesses in Section 9. But the proposed architecture is aspirational, not actionable. The gap between "what SMART did" and "what MIDIForge needs" is enormous.

---

### Agent 3: VSTi Engineering

**WEAKEST CLAIM:**
> "SynthAX + CTAG demonstrates exactly our text-to-instrument pipeline. The 80,000x speedup makes gradient-based parameter search practical."

SynthAX is a **toy synthesizer** with 78 parameters. It produces simple modular synthesis sounds. Comparing this to Surge XT (350 params) or Vital (200+ params with wavetable synthesis) is misleading. The 80,000x speedup is irrelevant because the sounds SynthAX produces are not remotely production-quality. You can't bridge the gap between SynthAX's "medium fidelity" sounds and professional VSTi with transfer learning — the synthesis algorithms are fundamentally different.

**CIRCULAR REASONING:**
The report proposes using differentiable synths for training, then transferring to real VSTi. But Section 7.4 admits: "Models trained on torchsynth/SynthAX won't directly transfer to real VSTi. The synthesis algorithms differ." And: "The 'sim-to-real' gap between differentiable synths and real VSTi proves too large to bridge." The strategy is acknowledged as likely to fail in the same document that proposes it.

**MISSING EVIDENCE:**
- "DawDreamer is our best option" — no benchmarking of DawDreamer's rendering speed for the MIDIForge use case. The report mentions "1-5x realtime" but provides no actual measurements.
- No evidence that Neural VSTi Emulators (Radical Idea A) can achieve sufficient fidelity for professional audio. The closest work (DiffMoog) handles its own modules, not arbitrary black-box VSTi.
- No evidence that VAE dimensionality reduction preserves the musically relevant parameter variations.

**FEASIBILITY:**
The "Neural VSTi Emulator" idea requires generating "1M+ random parameter configurations" and rendering short audio clips for each. At 500ms per render, that's ~139 hours of CPU time PER SYNTHESIZER. For 4 target synths, that's 556 hours just for data generation — before any training begins. This is feasible but the report doesn't acknowledge this cost.

**HIDDEN DEPENDENCIES:**
- GPLv3 license on DawDreamer and all major free synths (Surge XT, Vital, Dexed) means any code linking to them must also be GPLv3. This eliminates commercial deployment options.
- Spitfire/BBC SO/LABS products are explicitly called out as "not suitable for headless/programmatic use." This eliminates the highest-quality orchestral sounds from the pipeline.
- Free VSTi are "weak for realistic acoustic instrument emulation" (Section 7.1). This means the pipeline can only produce convincing electronic/synthetic music, not orchestral, acoustic, or hybrid genres.

**GRADE: B-** — Good inventory of tools and honest about limitations. But the "differentiable synth → real VSTi transfer" strategy is a known-hard problem presented as merely "a challenge."

---

### Agent 4: Codec-Based Audio Token Editing

**WEAKEST CLAIM:**
> "The same principle [discrete diffusion inpainting] could be extended to *selective replacement* of token subsequences (e.g., replace a measure, alter an instrument's part)."

The cited paper (arXiv:2507.08333) demonstrates inpainting of gaps **up to 750ms** in **monophonic or simple polyphonic music**. A measure of music at 120 BPM is 2000ms. "Replace a measure" is 2.67x beyond the demonstrated capability, and "alter an instrument's part" in a mix requires source separation in token space — something no one has demonstrated. This is extrapolation well beyond evidence.

**CIRCULAR REASONING:**
Section 5.4 proposes a hybrid MIDI + Codec architecture, and Section 8.1 recommends it as "the strongest approach." But Section 7 ("Why This Might Be WORSE Than MIDI") systematically destroys the codec approach: token sequences are 10-100x longer than MIDI, editing creates boundary artifacts, multi-pass editing degrades quality exponentially, and tokens are uninterpretable. The report argues for and against the same approach simultaneously without resolving the contradiction.

**MISSING EVIDENCE:**
- "DualCodec's subtraction method shows clean separation" — DualCodec is trained on SPEECH, not music. No evidence this works for music.
- No actual codec reconstruction quality numbers for AI-generated music specifically. All codec benchmarks are on clean music (MUSDB, MusicNet, MAESTRO).
- MIDI-VALLE is "directly relevant to MIDIForge" but handles **piano only**. Multi-instrument timbre conditioning is undemonstrated.

**FEASIBILITY:**
Training a "music-specific WavTokenizer" (Section 8.2, Experiment 1) is itself a significant research project. WavTokenizer was trained by a team at ICLR-submission level. Replicating and extending this for music-specific semantic-acoustic disentanglement would consume the entire 6-month budget for 3-5 people.

**HIDDEN DEPENDENCIES:**
- Depends on music-capable semantic-acoustic disentanglement existing (it doesn't — Section 4.3 admits SemantiCodec is the ONLY option, and it has "lower acoustic fidelity at bottom bitrate").
- The hybrid MIDI + Codec approach depends on Agent 1's transcription being accurate (which is itself uncertain) AND Agent 3's VSTi rendering being high-quality AND Agent 5's evaluation being meaningful.

**GRADE: B-** — The most intellectually honest report in its "Honest Weaknesses" section. But the recommendations don't reflect the severity of the weaknesses identified. If codec tokens are 10-100x longer than MIDI and editing creates artifacts, why is codec editing still recommended?

---

### Agent 5: Eval Architect

**WEAKEST CLAIM:**
> "Tier 1: Always-On Rewards (every training step) — Production Quality: MAA-PQ (windowed, aggregated), weight 0.25"

The report's own data shows FAD achieves tau=0.14 correlation with human preferences — **barely above random**. MAA has a **10-second receptive field** and "was trained primarily on diverse audio types, not specifically on professional music production standards." Yet the recommended reward stack puts MAA-PQ as the heaviest-weighted quality component. The report documents why the metric is unreliable, then recommends using it anyway.

**CIRCULAR REASONING:**
The report correctly identifies that "every metric we've discussed will be gamed by RL" (Section 7.1), then proposes an elaborate multi-metric reward stack to solve this. But if each individual metric can be gamed, combining them doesn't eliminate gaming — it just creates more complex failure modes. The report even quotes SMART's over-optimization result but doesn't explain why this time will be different.

**MISSING EVIDENCE:**
- "SongEval-trained models outperform Audiobox Aesthetics in predicting human-perceived musical quality" — this claim lacks specific comparative numbers. What's the tau or SRCC?
- The "Quality Diff Model" (Radical Idea 6.1) claims "Training data exists (multitrack sessions with pre/post-mastering versions)" but doesn't cite a single specific dataset of paired production stages.
- No evidence that the proposed 7-component reward function actually produces stable RL training. Multi-objective RL with 7+ signals is notoriously unstable.

**FEASIBILITY:**
The proposed reward stack requires: MAA-PQ, Human-CLAP, a custom MR-STFT anomaly detector, KL penalty, a SongEval-trained coherence model, per-instrument discriminators, a self-supervised consistency model, and an entropy-based diversity bonus. Building, training, and calibrating 8 separate models is a full-time project for a team. And this is BEFORE any actual RL training begins.

**HIDDEN DEPENDENCIES:**
- CMI-RewardBench (Section 2.3) was published in March 2026 — it's brand new and may have unresolved issues.
- The entire reward stack depends on human annotation. The report recommends "~5k expert-annotated pairs as a validation floor" — at what cost? Expert music annotation is expensive ($50-100/hour).
- Depends on MAA being a useful signal despite documented poor correlation. If the foundation reward is near-random, the whole tower collapses.

**GRADE: B+** — The best report for intellectual honesty. Section 7 ("Honest Weaknesses") is outstanding. But the recommended reward stack contradicts the weaknesses identified — it's as if the author wrote two different documents.

---

### Agent 6: Wildcard Thinker

**WEAKEST CLAIM:**
> "Score-guided enhancement (MIDI as prior) — MIDIForge's unique advantage. No competitor has this."

This is presented as the project's moat, but it assumes the MIDI transcription (Agent 1) is accurate. If the MIDI is wrong (which is likely for dense AI-generated music), the "score-guided enhancement" will actively HARM the audio by "correcting" things that were actually fine. A wrong MIDI prior is worse than no prior at all. This is not a moat — it's a liability unless transcription is near-perfect.

**CIRCULAR REASONING:**
The report recommends "Build on SonicMaster's foundation" as recommendation #1, noting SonicMaster already does text-conditioned flow-matching enhancement. But then claims MIDIForge needs to exist because of MIDI conditioning. If SonicMaster already handles the enhancement case, MIDIForge's only differentiation is MIDI conditioning — which, as shown above, depends on accurate transcription that doesn't yet exist.

**MISSING EVIDENCE:**
- "Groove injection from legendary recordings" is technically straightforward — no citation. Quantifying and transferring micro-timing deviations from one recording to another is an active research area, not "straightforward."
- "AI-artifact-specific degradation functions" assumes we can characterize and simulate Suno/Udio artifacts. No one has published a systematic study of AI music artifact types, let alone created simulation functions.
- "Consistency model distillation for deployment — AudioLCM shows 333x real-time is achievable" — AudioLCM is for generation, not enhancement. No evidence that enhancement models distill as well.

**FEASIBILITY:**
The report is a brainstorming document. Most ideas are at the "wouldn't it be cool if" stage, not the "here's how to build it" stage. Section 9 ("Honest Self-Critique") is commendable but brief. The top 5 recommendations are reasonable, but each one is itself a major project.

**HIDDEN DEPENDENCIES:**
- SonicMaster's training data (Jamendo) is permissively licensed but limited to ~25,000 tracks. Extending to AI-specific artifacts requires new dataset creation.
- "ControlNet for Audio Enhancement" depends on audio ControlNet existing — it doesn't.
- The "MIDIForge Producer Agent" requires all sub-agents to work independently first, creating the same cascading dependency problem as Agent 2's hierarchical RL.

**GRADE: B** — The most creative report and the most honest about its own impracticality. But creativity without feasibility analysis is just daydreaming. The "underrated" ideas are genuinely good; the rest is fantasy.

---

## 2. Cross-Cutting Attacks

### a) PIPELINE COMPLEXITY

Component count across all 6 agents:

**Agent 1:** Audio enhancer + Stem separator + Per-stem transcriber + Text prompt conditioner + Velocity refiner + Pitch bend estimator + CC estimator + MIDI assembler + Re-synthesis verifier = **9 components**

**Agent 2:** DPO bootstrap system + GRPO trainer + GAPT discriminator + MIDI agent + VSTi agent + Arrangement agent + Reward model + Proxy reward model = **8 components**

**Agent 3:** DawDreamer host + Pedalboard FX + Surge XT + Dexed + Vital + sfizz + VSCO2 samples + SynthAX differentiable synth + torchsynth trainer + DiffMoog matcher + Neural VSTi emulator + Dolby mastering API = **12 components**

**Agent 4:** WavTokenizer (music-specific, trained from scratch) + Discrete diffusion inpainter + MIDI-conditioned codec predictor + Codec-to-codec translator + Semantic-acoustic disentanglement model = **5 components**

**Agent 5:** MAA-PQ + Human-CLAP + MR-STFT anomaly detector + SongEval coherence model + per-instrument discriminators + self-supervised consistency model + diversity scorer + human evaluation pipeline = **8 components**

**Agent 6:** SonicMaster-style enhancer + FlashSR upsampler + Consistency distilled model + Per-band enhancer + Groove injector + Producer LLM agent = **6 components**

**TOTAL: ~48 distinct components.**

For 3-5 people in 6 months, this is **absolutely insane**. Even counting only the "core" pipeline (transcription + RL + VSTi rendering + evaluation), you have at minimum 20 components that need to work together. Professional software teams struggle with systems this complex at 10x the headcount.

### b) THE DATA PROBLEM

The project needs paired (AI-audio, studio-version) data. This **does not exist**.

- Agent 1 proposes creating it via Suno MIDI export, but Suno MIDI quality is unverified.
- Agent 6 proposes degrading studio recordings, but this creates (studio, degraded-studio) pairs, not (AI-audio, studio-version) pairs. AI-generated audio has fundamentally different artifacts than degraded studio audio.
- Agent 4 proposes training a music-specific codec from scratch, requiring yet another large dataset.

The closest existing dataset is SonicMaster's Jamendo-based 25K tracks, but these are real recordings degraded with generic audio degradations — NOT AI-generated audio enhanced to studio quality.

**The fundamental question nobody answers: where does the training data come from?** Without paired data, the entire supervised learning pipeline is blocked. The only alternative is RL, which depends on the reward signal (see below).

### c) THE EVALUATION PROBLEM

Agent 5 reports that FAD achieves tau=0.14 correlation with human preferences. Let's be explicit about what this means:

**tau=0.14 is essentially random.** Kendall's tau ranges from -1 to 1, where 0 is no correlation. At 0.14, the metric agrees with humans barely more than a coin flip. Even the BEST metric (MAD, tau=0.62) has 38% unexplained variance.

**If you train RL on a near-random reward signal, you get random policy updates.** The agent learns to game a signal that doesn't correspond to quality. Agent 2's entire RL strategy is predicated on having a meaningful reward, but Agent 5's own data shows current metrics are barely meaningful.

The proposed solution (multi-metric reward stack) doesn't fix this — it combines multiple weak signals. If each individual signal is gamed differently, the combined signal is gamed in some superposition of those failure modes. This is not a solution; it's complexity-hiding.

### d) THE "WILL SUNO JUST FIX THIS?" PROBLEM

Agent 6 explicitly raises this: "Suno v5 (September 2025) already shows dramatic quality improvement: Studio-grade 44.1 kHz audio, Distinct instrument separation, Human-like vocal expression, Editing tools."

If Suno v6 or v7 achieves native studio quality, MIDIForge's entire raison d'etre evaporates. The project is betting against Suno's rate of improvement — a losing bet given:
- Suno has hundreds of millions in funding
- Their team is 50-100+ engineers
- They have direct access to their model's internals (no transcription needed)
- They already ship editing tools (Warp Markers, Remove FX, Alternates)

**MIDIForge's moat claim is "MIDI conditioning."** But Suno has access to their OWN internal representations, which are richer than any MIDI transcription MIDIForge could produce. If Suno decides to offer studio-quality output or post-processing, they will do it better and faster.

### e) THE MIDI BOTTLENECK

Agent 1 lists what MIDI CANNOT capture:

| Missing | Impact |
|---------|--------|
| Vibrato as pitch bend sequences | Vocal/string expression destroyed |
| CC messages (expression, modulation) | Dynamic shaping lost |
| Articulation | Playing technique lost |
| MPE per-note expression | Polyphonic expression destroyed |
| Sound design elements (risers, sweeps, pads) | Non-note content lost |
| Microtuning | Tuning nuances lost |

Agent 1 admits: "A given audio spectrum could result from many combinations of velocity, pitch bend, modulation, and effects. Without instrument-specific models and priors, CC estimation will always be approximate."

**MIDI is a 1983 protocol designed for synthesizer control, not audio representation.** Converting rich AI-generated audio to MIDI is like converting a photograph to a pencil sketch — you can reconstruct a version of it, but it will never match the original. Agent 4's codec approach exists precisely because MIDI is insufficient, but Agent 4's approach has its own fatal problems (Section 7 of that report).

The core hypothesis of MIDIForge — that you can go AI audio → MIDI → VSTi → studio audio — has an irreducible information loss at step 1 that cannot be recovered.

### f) THE COMPUTE REALITY

Let's do the math for CPU-only VSTi rendering in an RL loop:

**Setup:**
- GRPO: 8 groups x 8 completions = 64 rollouts per iteration
- Each rollout produces a multi-track MIDI (say 5 instruments)
- Each track rendered through VSTi: ~500ms per 10-second clip (Agent 3's estimate)
- Each rollout: 5 tracks x 500ms = 2,500ms = 2.5 seconds
- Per iteration: 64 rollouts x 2.5s = 160 seconds of rendering

**For 1000 RL steps:**
- 1000 x 160 seconds = 160,000 seconds = **44.4 hours of pure CPU rendering**
- This does NOT include: model inference, reward computation, gradient updates, data loading
- This is for 10-second clips only. Full songs (3-5 minutes) multiply this by 18-30x

**Realistic total for 1000 steps with full songs:**
- 44.4 hours x 20 (for 3-min songs) = **888 hours = 37 days of continuous rendering**

**With 32-core parallel rendering (Agent 2's suggestion):**
- 888 / 32 = **~28 hours**, but only if you have 32 CPU cores dedicated to rendering AND can parallelize VSTi instances (many VSTi have licensing restrictions on concurrent instances)

This is PER EXPERIMENT. RL typically requires hyperparameter sweeps (5-10 runs minimum). So 280-1400 hours of compute just for rendering, before you've done anything else.

**Agent 2's estimate of "200-600 A100-hours, $400-$1,200"** is laughably optimistic because it doesn't account for the CPU rendering bottleneck — A100 GPU hours are irrelevant when the bottleneck is CPU-only VSTi rendering.

### g) RADICAL IDEAS SMELL TEST

| Agent | Idea | Rating | Reasoning |
|-------|------|--------|-----------|
| 1 | Fine-tune on Suno MIDI export | **REAL** | Actionable, data obtainable, but quality unknown |
| 1 | Use AI generator internal representations | **FANTASY** | Suno/Udio are closed-source, will never open up |
| 1 | Joint transcription + expression model | **MAYBE** | Requires new architecture and training data that doesn't exist |
| 1 | Text prompt conditioning for transcription | **MAYBE** | MidiCaps provides data; text conditioning is proven elsewhere |
| 1 | Adversarial domain adaptation | **REAL** | All components exist; main question is domain gap size |
| 1 | Re-synthesis feedback loop | **MAYBE** | Non-differentiable VSTi rendering makes this very hard |
| 1 | Crowdsourced correction with active learning | **REAL** | Standard approach, but requires a user base |
| 2 | Self-play adversarial quality competition | **FANTASY** | Converges to adversarial examples, not better music |
| 2 | Curriculum learning single to full arrangement | **MAYBE** | Sensible in theory, untested for this domain |
| 2 | Cross-domain transfer from image/robotics RL | **FANTASY** | Piano rolls are NOT images in any meaningful ML sense |
| 2 | LLM-as-policy for MIDI editing | **MAYBE** | Interesting but adds enormous complexity |
| 2 | Constitutional AI for music quality | **FANTASY** | LLMs can't hear well enough; principles too vague |
| 2 | Speculative decoding for fast rollouts | **REAL** | Standard technique, applicable here |
| 2 | RAG for RL | **MAYBE** | Could work as grounding, but unclear reward impact |
| 3 | Neural VSTi Emulator | **MAYBE** | Fidelity loss is the killer; useful only as gradient proxy |
| 3 | Audio-conditioned VSTi rendering | **MAYBE** | Prior art exists but cross-VSTi is novel and hard |
| 3 | Universal instrument adapter | **FANTASY** | Meta-learning across fundamentally different parameter spaces |
| 3 | Full DAW automation via REAPER | **REAL** | Engineering work, not research |
| 3 | Perceptual parameter space navigation | **MAYBE** | CLAP embeddings exist; VSTi mapping is the hard part |
| 3 | Ensemble rendering with auto orchestration | **FANTASY** | Orchestration is an unsolved creative AI problem |
| 3 | Continuous preset evolution | **REAL** | MAP-Elites on synth params is well-established |
| 4 | Audio Photoshop (diffusion inpainting on tokens) | **MAYBE** | Demonstrated at small scale (750ms); scaling unclear |
| 4 | Codec-to-codec translation | **MAYBE** | Trivially obtainable training data; unclear fidelity |
| 4 | Multi-resolution editing | **FANTASY** | Cross-resolution consistency is an unsolved problem |
| 4 | Codec latent space as RL state space | **MAYBE** | Reward design is the bottleneck, not the state space |
| 4 | Audio upscaling in token space | **REAL** | Coarse-to-fine is established; extension to music is natural |
| 4 | Codec token interpolation | **FANTASY** | Discrete token spaces don't interpolate well |
| 4 | Adversarial token refinement | **MAYBE** | Straight-through estimators work poorly in practice |
| 5 | Quality diff model (spectrogram improvement maps) | **REAL** | Architecturally straightforward; training data is the question |
| 5 | Multimodal LLM as judge | **MAYBE** | Too slow/expensive for RL reward; useful for validation |
| 5 | Self-supervised training on production stages | **MAYBE** | Good idea; paired data availability is the bottleneck |
| 5 | Physiological signals (EEG/GSR) | **FANTASY** | Equipment cost, individual variation, emotion != quality |
| 5 | Genre-conditional rewards | **REAL** | Standard conditional architecture |
| 5 | Production-aware reward via mixing console sim | **MAYBE** | Interesting proxy for "professionally processed" |
| 5 | Ensemble of specialized micro-judges | **REAL** | Good engineering practice; calibration is the challenge |
| 6 | Score-guided enhancement (MIDI as prior) | **REAL** | IF transcription is accurate (big if) |
| 6 | SonicMaster-style text-conditioned enhancement | **REAL** | Already exists and works |
| 6 | Consistency model distillation | **REAL** | Proven technique for deployment |
| 6 | AI-artifact-specific degradation functions | **REAL** | Low-hanging fruit |
| 6 | Groove injection | **MAYBE** | "Technically straightforward" is unsubstantiated |
| 6 | ControlNet for Audio | **FANTASY** | Doesn't exist; building it is a full research project |
| 6 | AlphaFold-style recycling | **FANTASY** | Agent 6's own self-critique agrees |
| 6 | Calibrated SDEdit for music | **MAYBE** | Noise schedule learning is research, not engineering |
| 6 | Multi-agent debate for mixing | **FANTASY** | Agent 6's own self-critique agrees |

**Summary:** 13 REAL, 18 MAYBE, 11 FANTASY across all agents. The project's idea generation skews toward aspiration over implementation.

---

## 3. THE KILL LIST

### Kill Immediately

1. **Agent 1, Idea 5.2: "Use AI Generator's Internal Representations"** — Suno and Udio are closed-source and will never provide access to intermediate representations. This is pure fantasy. Kill it.

2. **Agent 2, Idea 7.1: "Self-Play / Adversarial Quality Competition"** — Population-based training with Elo ratings for music generation is unproven, computationally prohibitive, and likely to converge to adversarial examples. Kill it.

3. **Agent 2, Idea 7.5: "Constitutional AI for Music Quality Principles"** — LLMs cannot reliably evaluate audio quality. Agent 5's own data shows current models achieve ~50% agreement with humans. Kill it.

4. **Agent 3, Idea C: "Universal Instrument Adapter"** — Meta-learning across fundamentally different parameter spaces (FM vs. wavetable vs. subtractive vs. sampler) is an unsolved problem in ML. Kill it.

5. **Agent 3, Idea F: "Ensemble Rendering with Automatic Orchestration"** — Automatic orchestration is itself a major unsolved problem. Adding it to MIDIForge bloats the scope impossibly. Kill it.

6. **Agent 4, Idea 6c: "Multi-Resolution Editing"** — Requires training 4 different codecs, a cascade model for inter-level consistency, and a UI for multi-resolution editing. This is a 5-year PhD thesis, not a 6-month project. Kill it.

7. **Agent 5, Radical Idea 6.4: "Physiological Signals (EEG/GSR)"** — Equipment cost, individual variation, and the emotion!=quality conflation make this impractical for anything except a neuroscience PhD. Kill it.

8. **Agent 6: "AlphaFold-style recycling"** — The agent's own self-critique kills this. Standard diffusion already does iterative refinement. Kill it.

9. **Agent 6: "Multi-agent debate for mixing"** — The agent's own self-critique kills this too. Massive inference cost for marginal gain. Kill it.

10. **The entire hierarchical 3-level multi-agent RL system (Agent 2, Section 6.3)** — No team of 3-5 people can build, train, and debug a 3-level hierarchical RL system with separate arrangement, MIDI, and VSTi agents in 6 months. This is a fantasy architecture. Kill it.

### Kill Unless Core Hypothesis Validated First

11. **The full codec-based approach (Agent 4)** — Unless a music-specific semantic-acoustic codec is demonstrated to work, this entire direction is premature. It should be a contingency plan, not a primary track.

12. **VSTi parameter optimization via RL (Agent 2 + Agent 3)** — Unless the sim-to-real gap between differentiable synths and real VSTi can be bridged, this adds enormous complexity for minimal benefit. Use preset selection instead.

---

## 4. WHAT WOULD ACTUALLY WORK?

### Simplest Version Producing Real Results

**The "SonicMaster+MIDI" Pipeline:**

1. Transcribe AI audio to MIDI using YourMT3+ (zero-shot, no fine-tuning initially)
2. Render MIDI through decent free VSTi (Surge XT, sfizz + VSCO2) using DawDreamer
3. Use SonicMaster-style text-conditioned enhancement on the rendered audio
4. A/B test against original AI audio with human listeners

That's it. Four steps, four existing tools, zero novel research needed. If this doesn't produce better audio than the Suno original, the entire MIDIForge thesis is wrong and you save 5 months. If it does, you have a foundation to iterate on.

### 2-3 Ideas Strong Enough to Survive Scrutiny

1. **Fine-tune YourMT3+ on Suno MIDI exports (Agent 1, Idea 5.1)** — This is the most actionable research contribution. The data is obtainable, the model exists, noise-robust training is well-studied. The key risk (Suno MIDI quality) can be quantified in 2 weeks.

2. **AI-artifact-specific degradation functions for training data (Agent 6)** — Characterize Suno/Udio-specific artifacts systematically and create simulation functions. This creates training data that is actually domain-relevant, unlike generic audio degradation. Low-hanging fruit with high impact.

3. **DPO with multi-dimensional reward for MIDI refinement (Agent 2 + Agent 5)** — Start with DPO (cheap, offline) using the MAD metric + MAA-PQ as reward signals. This avoids the rendering bottleneck of online RL while still improving output quality. If DPO works, graduate to GRPO. If it doesn't, the reward signal is the problem.

### Single Biggest Risk to the Entire Project

**The MIDI transcription quality on AI-generated audio.**

Everything downstream depends on this. If YourMT3+ produces 60% F1 on Suno output (which is a realistic possibility for dense multi-instrument AI mixes), the resulting MIDI will have ~40% wrong/missing notes. Rendering this through VSTi will produce music that is WORSE than the original AI audio, not better.

The entire pipeline is: AI audio -> MIDI -> VSTi audio. If step 1 is lossy beyond recovery, step 2 cannot fix it. This is the single-point-of-failure that must be validated FIRST.

### First Experiment to Validate/Invalidate the Core Hypothesis

**The "Transcribe-Render-Compare" Experiment (1-2 weeks):**

1. Take 50 Suno-generated songs across genres
2. Run YourMT3+ (zero-shot) on each
3. Render the resulting MIDI through basic VSTi (General MIDI soundfont)
4. Ask 20 human listeners: "Which sounds more like professional music — A (original Suno) or B (re-rendered)?"
5. If B wins <30% of the time, the core hypothesis is invalidated
6. If B wins >50% of the time, proceed with full pipeline development

This experiment costs ~$200 (human evaluation) and 2 weeks. It answers the existential question before any significant investment.

---

## 5. QUESTIONS THE TEAM MUST ANSWER

A wrong answer to ANY of these means the project should be abandoned or fundamentally redesigned:

1. **What is YourMT3+'s actual F1 score on Suno-generated audio?** If it's below 70%, the MIDI-based pipeline is unviable. Have you measured this? (Answer: No.)

2. **What is the quality of Suno's MIDI export?** If it's below 80% note accuracy, using it as training data will poison the model. Have you measured this? (Answer: No.)

3. **Does VSTi-rendered MIDI from AI-generated audio sound better than the original AI audio to human listeners?** If not, the entire project premise is wrong. Have you tested this? (Answer: No.)

4. **What is your reward signal for RL?** If FAD (tau=0.14) is near-random and MAA has a 10-second window, what specific metric will you use to train RL that correlates with human quality judgments? (Answer: An untested 7-component reward stack.)

5. **How will you handle genres where VSTi sounds worse than AI generators?** Suno is arguably better than free VSTi at producing convincing vocals, guitar, and orchestral sounds. What's the plan when the VSTi rendering is a downgrade? (Answer: Not addressed.)

6. **What is your competitive moat if Suno adds post-processing in their next release?** Suno already has editing tools. If they add "enhance to studio quality" as a feature, what does MIDIForge offer that's different? (Answer: "MIDI conditioning" — which depends on accurate transcription.)

7. **How will you render 64 rollouts x 5 instruments x 3-minute songs through VSTi in an RL loop?** The math says ~37 days of continuous rendering per 1000 RL steps. What's your actual compute plan? (Answer: "Proxy reward model" and "async rendering" — both handwaved.)

8. **Who is the user?** Is MIDIForge for music producers who want to customize AI output? For AI music companies who want better output? For researchers studying music generation? Different users need different things. (Answer: Not specified in any report.)

9. **What does "studio quality" actually mean, operationally?** What specific, measurable criteria distinguish "studio quality" from "AI quality"? If you can't define the target, you can't reach it. (Answer: A vague combination of "production quality," "instrument realism," and "temporal coherence" — none precisely defined.)

10. **Given the 48-component architecture, what's the MVP?** What is the absolute minimum viable product that delivers value to a user? If it takes all 48 components working together to produce any value, the project will never ship. (Answer: Not explicitly defined. The "Simplest Version" above is my suggestion, not the team's.)

---

## Final Assessment

MIDIForge is an ambitious research vision with solid literature reviews and honest self-critique in each agent report. The problem is real — AI-generated music does sound worse than studio music. But the proposed solution is an engineering Rube Goldberg machine where every component depends on every other component working, no component has been validated, and the core hypothesis (AI audio -> MIDI -> VSTi -> better audio) rests on untested assumptions.

**The team should spend 2 weeks running the "Transcribe-Render-Compare" experiment before investing another minute on architecture design.** If the basic loop doesn't work with existing tools, no amount of RL, codec editing, or multi-agent hierarchies will save it.

---

*Devil's Advocate Report compiled 2026-03-16. All claims are intended to strengthen the project by exposing weaknesses early.*
