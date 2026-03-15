# Agent 1: Transcription Scout Report — MIDIForge

**Mission:** Convert AI-generated music (Suno, Udio) into precise MIDI for VSTi re-rendering.

---

## 1. State of the Art: Multi-Instrument Transcription Models (2024-2026)

### 1.1 MT3 (Multi-Task Multitrack Music Transcription)

Google Magenta's T5X-based Transformer model that pioneered sequence-to-sequence multi-instrument transcription. Uses a spectrogram encoder and token-based decoder to output MIDI-like events.

- **Slakh2100 Multi-instrument F1:** ~62.0
- **Slakh2100 Onset F1 (instrument-agnostic):** 81.9
- **MAESTRO Piano F1:** 94.86
- **URMP Multi F1:** 59.0

Paper: [MT3: Multi-Task Multitrack Music Transcription](https://openreview.net/forum?id=iMSjopcOn0p)
Code: [github.com/magenta/mt3](https://github.com/magenta/mt3)

### 1.2 YourMT3+ (2024) — Current Best Open System

Extends MT3 with hierarchical attention transformer (PerceiverTF) in time-frequency domain, mixture-of-experts (MoE) routing, multi-channel decoding for incomplete annotations, and intra/cross-stem augmentation. Parameter increase <2.5% over MT3.

**Key Benchmark Results (YPTF.MoE+Multi, best config):**

| Dataset | Metric | YourMT3+ | MT3 Baseline |
|---------|--------|----------|-------------|
| MAESTRO v3 (Piano) | Note F1 | 94.80 | 94.86 |
| MAPS (Piano, unseen) | Note F1 | **87.73** | 80.62 |
| MusicNet Strings (EM) | Note F1 | **89.39** | 80.00 |
| Slakh2100 Multi | Multi F1 | **74.84** | 62.0 |
| Slakh2100 (Onset, inst-agnostic) | Onset F1 | **84.56** | 81.9 |
| URMP Multi | Multi F1 | **67.98** | 59.0 |
| MIR-ST500 (Singing Voice) | Note F1 | 72.05 | 70.73 |

**Critical weakness:** On commercial pop recordings (RWC-Pop), most non-primary instruments scored **below 10% F1**, revealing substantial domain gaps with synthetic training data.

**Ablation highlights:**
- Intra-stem augmentation: +4.8 Onset F1
- Cross-stem augmentation: +4.0 Onset F1, +7.2 Offset F1
- PTF encoder: +1.8 Onset F1
- MoE: +1.5 Onset F1
- Multi decoder: +1.8 Onset F1

Training: 2x NVIDIA A100, BFloat16, 300K steps, AdamWScale optimizer.

Paper: [YourMT3+: Multi-instrument Music Transcription with Enhanced Transformer Architectures and Cross-dataset Stem Augmentation](https://arxiv.org/abs/2407.04822)

### 1.3 MusicFM + Multi-Decoder (2024-2025)

Self-supervised conformer-based foundation model pretrained via BEST-RQ masked token modeling. When used as encoder backbone with multi-instrument decoders:

- **Slakh2100 Multi-instrument F-measure:** 0.83 (~83%)
- ~370M parameters
- Efficient long-context decoding

This represents the strongest reported multi-instrument F1 on Slakh2100.

The MIROS system (Music Information Retrieval Osnabruck) at the 2025 AMT Challenge extended YourMT3+ by using MusicFM as the encoder backbone.

Paper: [A Foundation Model for Music Informatics (ICASSP 2024)](https://www.researchgate.net/publication/379816386_A_Foundation_Model_for_Music_Informatics)
Also: [Music Foundation Model as Generic Booster for Music Downstream Tasks](https://arxiv.org/abs/2411.01135)
Code: [github.com/minzwon/musicfm](https://github.com/minzwon/musicfm)

### 1.4 Basic Pitch / NeuralNote

Spotify's lightweight CNN model for monophonic/polyphonic transcription. NeuralNote wraps Basic Pitch as a real-time VST/AU plugin using RTNeural + ONNXRuntime.

- **Vocal datasets:** Frame-level accuracy ~63%, Note F-measure (no offset) ~52%
- **Strengths:** Real-time, lightweight, excellent for monophonic sources (vocals, bass)
- **Weaknesses:** No multi-instrument support, limited polyphonic accuracy

Code: [github.com/spotify/basic-pitch](https://github.com/spotify/basic-pitch)
Plugin: [github.com/DamRsn/NeuralNote](https://github.com/DamRsn/NeuralNote)

### 1.5 Omnizart

General-purpose AMT toolbox covering piano, drums, vocals, chords, and beat tracking.

- **MAESTRO Piano:** 79.57 Note F1, 72.50 Frame F1
- **Strengths:** Broad instrument coverage, integrated toolbox
- **Weaknesses:** Lower accuracy than specialized models, aging architecture

Paper: [Omnizart: A General Toolbox for Automatic Music Transcription](https://arxiv.org/abs/2106.00497)
Code: [github.com/Music-and-Culture-Technology-Lab/omnizart](https://music-and-culture-technology-lab.github.io/omnizart-doc/)

### 1.6 2025 AMT Challenge Results

The 2025 Automatic Music Transcription Challenge benchmarked systems on 76 newly composed pieces (8 instruments: piano, violin, cello, flute, bassoon, trombone, oboe, viola; up to 3 per piece, ~20s each).

- **8 teams submitted** valid solutions; **2 outperformed the MT3 baseline**
- Most top submissions adopted **sequence-to-sequence paradigm extending MT3** with: self-supervised encoders (MusicFM), MoE routing, hierarchical time-frequency attention, cross-dataset augmentation, auxiliary onset/offset losses
- Remaining difficulties: **polyphony and timbre variation**
- Future directions: broader genre coverage, stronger emphasis on instrument detection

Challenge site: [ai4musicians.org/transcription/2025transcription.html](https://ai4musicians.org/transcription/2025transcription.html)
Results paper: [Advancing Multi-Instrument Music Transcription: Results from the 2025 AMT Challenge (NeurIPS 2025)](https://openreview.net/forum?id=NG187AZ71W)

---

## 2. Stem Separation as Preprocessing

### 2.1 Current SOTA Stem Separators

**BS-RoFormer (ByteDance, 2023-2025)**
- Band-Split RoPE Transformer architecture
- First place in Sound Demixing Challenge (SDX'23)
- As of early 2026, the **SW variant is the leading model for 6-stem separation**
- Uses rotary position embeddings + hierarchical transformers for inner-band and inter-band modeling
- Code: [github.com/lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer)
- Training framework: [github.com/ZFTurbo/Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)

**Hybrid Transformer Demucs v4 (Meta)**
- Hybrid spectrogram/waveform model with cross-domain Transformer Encoder
- MUSDB18 SDR: **9.20 dB** (with sparse attention + per-source fine-tuning)
- Processes segments up to 12.2 seconds
- Code: [github.com/facebookresearch/demucs](https://github.com/facebookresearch/demucs)

**Mel-Band RoFormer**
- Extends BS-RoFormer with mel-scale-based projection
- Superior for vocals and drums separation

**Comparative SDR:**
- Music.AI's technology: **15.8% higher average SDR** than nearest competitor
- BS-RoFormer ensembles: top MUSDB18HQ benchmarks
- Demucs v4: 9.20 dB SDR on MUSDB

### 2.2 Suno 12-Stem Extraction

Suno Studio can extract up to **12 time-aligned WAV stems** from generated audio. These are useful but imperfect — they're derived from the already-rendered audio, not from internal symbolic representations.

### 2.3 Diff-DMX: Generative Separation

Diff-DMX formulates vocal separation as a **diffusion probabilistic model**. Rather than masking, it **resynthesizes** stems conditioned on the input mixture, mathematically guaranteeing mixture consistency.

- **Diff-DMX-RT:** Achieves 20.78 dB SIR on MUSDB
- Represents a paradigm shift: separation as conditional generation, not masking
- Advantage for transcription: potentially cleaner separated stems with fewer artifacts

Reference: [Multi-Source Diffusion Models for Simultaneous Music Generation and Separation](https://arxiv.org/abs/2302.02257)

### 2.4 Quantified Improvement from Preprocessing

While no single paper provides a direct "transcription F1 with/without stem separation" comparison, the evidence strongly supports preprocessing:

1. **YourMT3+ demonstrated direct vocal transcription** without separation, achieving 72.05 F1 on MIR-ST500 — but this is below what specialized vocal transcription achieves on separated stems
2. The **RWC-Pop results (<10% F1 for non-primary instruments)** in mixture settings vs. **74.84 F1 on Slakh2100** (synthetic stems) demonstrates the massive benefit of clean sources
3. Going from 4-stem to 6+ stem separation provides more instrument-specific inputs to transcription models
4. **Estimated improvement:** Based on cross-referencing mixture vs. stem results, stem separation likely provides **+15-30 F1 points** for non-primary instruments in complex mixes

---

## 3. The Expression Gap

### 3.1 The Problem

Standard transcription models output **note-on, note-off, pitch, and velocity** — the bare minimum MIDI representation. For VSTi re-rendering to sound convincing, we need:

- **Velocity (dynamics):** How hard each note is struck
- **Pitch bends:** Vibrato, portamento, slides, bends
- **CC messages:** Sustain pedal (CC64), expression (CC11), modulation (CC1), breath (CC2)
- **Articulations:** Legato, staccato, marcato, pizzicato
- **Tempo/rubato:** Micro-timing deviations from the grid

### 3.2 DiffVel: Diffusion-Based Velocity Estimation

Expands DiffRoll (a diffusion model for piano transcription) with **double conditioning** on audio + score information.

- Applies noise removal as post-processing for velocity estimation
- Shows promise in note-level MIDI velocity estimation
- Piano-focused currently

Paper: [DiffVel: Note-Level MIDI Velocity Estimation for Piano Performance by a Double Conditioned Diffusion Model](https://www.researchgate.net/publication/396400325)

### 3.3 Score-Informed Transformer for Velocity (2025)

A modular, lightweight **score-informed Transformer correction module** that refines velocity estimates from AMT systems.

- Integrated with HPT, HPPNet, DynEst
- Trained on MAESTRO, generalizes to SMD and MAPS
- Score-HPT: **new SOTA for velocity estimation**, adding only **1M parameters**
- Reduces velocity estimation errors consistently

Paper: [Score-Informed Transformer for Refining MIDI Velocity in Automatic Music Transcription](https://arxiv.org/abs/2508.07757)

### 3.4 ViolinDiff: Pitch Bend Conditioning (ICASSP 2025)

A two-stage diffusion framework:
1. Stage 1: Estimates F0 contour as pitch bend information
2. Stage 2: Generates mel spectrogram incorporating expressive details

Key contributions:
- **Bend roll:** New encoding scheme for polyphonic F0 contour
- Novel evaluation metric for vibrato prediction
- Handles both monophonic and polyphonic pitch bends simultaneously

Paper: [ViolinDiff: Enhancing Expressive Violin Synthesis with Pitch Bend Conditioning](https://arxiv.org/abs/2409.12477)
Code: [github.com/daewoung/ViolinDiff](https://github.com/daewoung/ViolinDiff)

### 3.5 Joint Dynamics + Metrical Structure Estimation

Multi-task network jointly predicting:
1. Dynamic levels
2. Change points
3. Beat positions
4. Downbeat positions

Uses Multi-gate Mixture-of-Experts (MMoE) over Bark-scale specific loudness features.

Key finding: **Dynamics estimation is more vulnerable to musical variation than onset prediction.**

Paper: [Joint Estimation of Piano Dynamics and Metrical Structure with a Multi-task Multi-Scale Network](https://arxiv.org/html/2510.18190)

### 3.6 Pianist Transformer (2025)

Focuses on expressive piano performance rendering from score to MIDI, modeling timing, velocity, and pedaling.

Paper: [Pianist Transformer: Towards Expressive Piano Performance](https://arxiv.org/pdf/2512.02652)

### 3.7 Gap Assessment

| Expression Dimension | Research Status | Transcription Feasibility |
|---------------------|-----------------|--------------------------|
| Velocity/dynamics | Active research, SOTA improving | Good (piano); Moderate (other instruments) |
| Pitch bend/vibrato | Emerging (ViolinDiff) | Moderate (monophonic); Poor (polyphonic) |
| Sustain pedal (CC64) | Addressed in piano transcription | Good (piano only) |
| Other CC messages | Almost no research | Poor |
| Articulations | No dedicated transcription models | Poor |
| Micro-timing/rubato | Partially captured by onset detection | Moderate |

---

## 4. AI-Audio-Specific Challenges

### 4.1 How AI Artifacts Affect Transcription

AI-generated music (Suno v5, Udio) exhibits unique characteristics that confuse transcription models:

1. **Spectral smearing:** Diffusion/autoregressive models produce slightly blurred spectral content, creating ambiguous pitch boundaries
2. **Phantom harmonics:** AI generators sometimes produce non-physical harmonic relationships that don't correspond to real instruments
3. **Vocal artifacts:** Metallic/robotic qualities in AI vocals, especially at phrase boundaries
4. **Lossy compression artifacts:** Suno outputs MP3, introducing additional high-frequency loss
5. **Instrument blending:** AI audio doesn't have discrete "instruments" — it's a continuous audio signal that mimics instrument-like timbres
6. **Non-standard tuning:** AI models may not perfectly tune to A440
7. **Lyric hallucination artifacts:** Vocal garbling where lyrics become nonsensical (reduced to <5% in Suno v5)

### 4.2 Artifact Mitigation Approaches

**Pre-transcription cleanup:**
- Specialized AI audio denoising (e.g., [denoiseai.net](https://www.denoiseai.net/) for AI-music-specific noise)
- Stem separation as implicit denoising (isolating instrument tracks removes cross-talk artifacts)
- Resemble Enhance for speech/vocal cleanup

**Audio restoration challenge (2025):**
- BS-RoFormer-based systems won the Music Source Restoration Challenge 2025
- MMSNR score: 4.4623, FAD score: 0.1988

**Suno-specific workflow:**
1. Export 12-stem WAV from Suno Studio
2. Further refine stems with BS-RoFormer/Demucs
3. Run per-stem transcription
4. Merge and de-duplicate MIDI

### 4.3 The Fundamental Domain Gap

Models trained on MAESTRO (real piano recordings) or Slakh2100 (synthesized from standard soundfonts) have **never seen AI-generated audio**. The spectral characteristics of Suno/Udio output differ from both real recordings and standard synthesis. This domain mismatch is arguably the **single biggest challenge** for MIDIForge.

---

## 5. Radical Ideas

### Idea A: Fine-Tune on Suno Output Using Suno's Own MIDI Export as Noisy Ground Truth

**Concept:** Generate thousands of songs via Suno, extract their MIDI stems (noisy but directionally correct), and use these as weak supervision to fine-tune YourMT3+ on Suno's audio domain.

**Why it could work:**
- Bridges the domain gap between training data (MAESTRO/Slakh) and target data (Suno audio)
- Suno's MIDI is "useful for inspiration" — rough but captures chord progressions and melodic contours
- Noisy label training is well-established (MixUp, label smoothing, confident learning)

**Implementation:**
1. Generate 5,000+ Suno songs across genres
2. Extract 12 stems + MIDI per song
3. Use MIDI as noisy labels; apply confident learning to filter high-error samples
4. Fine-tune YourMT3+ with domain adaptation (freeze encoder, fine-tune decoder initially)
5. Progressively unfreeze layers

**Risk:** Suno's MIDI has "incomplete chord transcriptions, misaligned rhythmic values, oversimplified complex passages" — noise may be too structured (systematic errors) rather than random.

**Feasibility: HIGH** — This is the single most impactful thing a small team could do.

### Idea B: Access AI Generator's Internal Representations

**Concept:** Instead of transcribing audio post-hoc, extract symbolic information from the generator's latent space.

**Why it's appealing:**
- Suno/Udio models likely have internal representations that are closer to symbolic music than their audio output
- If the model internally reasons about pitch/rhythm before rendering audio, intercepting this would bypass transcription entirely

**Reality check:**
- Suno/Udio are closed-source commercial models — no access to internals
- Open-source alternatives (MusicGen, Stable Audio) use continuous latent spaces, not symbolic representations
- Most modern generators work in mel-spectrogram or waveform latent space, which is still essentially "audio" — not MIDI

**Alternative angle:** Use **open-source models** (MusicGen, Stable Audio Open) where you CAN access internals. Train a probe to extract pitch/timing from latent representations. If successful, this could inform how to better transcribe closed-source outputs.

**Feasibility: LOW-MEDIUM** for closed-source; MEDIUM for open-source research.

### Idea C: Joint Transcription + Expression Model

**Concept:** Build a single model that simultaneously outputs notes AND expression parameters (velocity, pitch bends, CC messages).

**Architecture proposal:**
```
Audio -> MusicFM Encoder -> Shared Latent ->
  |-- Note Decoder (onset, offset, pitch, instrument)
  |-- Velocity Decoder (per-note dynamics)
  |-- Pitch Bend Decoder (per-frame F0 contour -> bend roll)
  |-- CC Decoder (pedal, expression, modulation)
  +-- Articulation Classifier (legato/staccato/etc.)
```

**Why multi-task helps:**
- Expression cues are correlated with note events (e.g., note onset informs velocity, pitch trajectory informs bend)
- Shared encoder amortizes computation
- Joint training provides regularization

**Key challenge:** No training dataset exists with all these annotations simultaneously. Would need to combine MAESTRO (notes + velocity + pedal) with ViolinDiff's bend annotations and synthetic CC data.

**Feasibility: MEDIUM** — Technically sound but data-limited.

### Idea D: Text Prompt Conditioning for Better Transcription

**Concept:** Provide the transcription model with text metadata from the generation prompt (genre, instruments, tempo, mood) to improve accuracy.

**Implementation:**
- Extend YourMT3+ with a text encoder (e.g., CLIP or T5-small)
- Cross-attend text embeddings into the transcription decoder
- Text prompt: "rock song, electric guitar, bass, drums, 120 BPM"
- Model uses this as a prior: expect guitar-like timbres, rhythm section, specific tempo

**Why it helps:**
- Reduces instrument identification ambiguity
- Provides tempo/key priors that constrain the search space
- Suno/Udio users already provide text prompts — this metadata is free

**Analogy:** Similar to how MIDI-LLM ([arxiv.org/abs/2511.03942](https://arxiv.org/abs/2511.03942)) uses text to condition MIDI generation, we condition MIDI *transcription*.

**Feasibility: HIGH** — Relatively simple to implement, large potential payoff.

### Idea E: Iterative Transcription-Synthesis Refinement Loop

**Concept:** Use VSTi re-rendering as a self-supervised signal. Transcribe -> render with VSTi -> compare rendered audio to original -> refine transcription.

**Algorithm:**
1. Initial transcription: Audio -> MIDI_0
2. Render: MIDI_0 -> VSTi -> Audio_0'
3. Compute perceptual loss: L(Audio, Audio_0')
4. Gradient or search-based refinement: MIDI_0 -> MIDI_1
5. Repeat until convergence

**Why it could work:**
- Directly optimizes for the end goal (re-rendered audio matching original)
- VSTi rendering is differentiable if using DDSP-style synthesis
- Can fix systematic transcription errors (wrong octave, missing notes) through analysis-by-synthesis

**Challenge:** Requires differentiable or approximately differentiable VSTi rendering. DDSP (Differentiable Digital Signal Processing) is a possible pathway.

**Feasibility: MEDIUM-HIGH** — Novel and promising but engineering-heavy.

### Idea F: Ensemble Multi-Model Voting with Confidence Weighting

**Concept:** Run multiple transcription models (YourMT3+, Basic Pitch, Omnizart, per-stem specialized models) and merge results using confidence-weighted voting.

**Why it works:**
- Different models have complementary strengths (Basic Pitch for melody, YourMT3+ for polyphony, Omnizart for drums)
- Ensemble methods consistently outperform individual models in ML competitions
- Can weight by instrument type and frequency range

**Implementation:**
1. Separate stems (BS-RoFormer, 6-stem)
2. Run YourMT3+ on full mix (multi-instrument aware)
3. Run Basic Pitch on vocal stem
4. Run Omnizart drum module on drum stem
5. Merge with conflict resolution: if models agree on a note, keep it; if they disagree, use the model with historically higher accuracy for that instrument

**Feasibility: HIGH** — Straightforward engineering, no model training required.

### Idea G: Curriculum Learning from Clean to AI-Generated Audio

**Concept:** Train transcription models progressively — start with clean synthetic audio (Slakh2100), then introduce increasing levels of AI-audio-like degradation, finally fine-tune on actual AI-generated audio.

**Degradation curriculum:**
1. Clean synthesized audio (Slakh)
2. + Reverb, EQ, compression
3. + Spectral smearing (simulating diffusion artifacts)
4. + Lossy codec artifacts (MP3 encoding)
5. Actual Suno/Udio audio with noisy MIDI labels

**Feasibility: HIGH** — Well-established training technique.

---

## 6. Datasets

### 6.1 Primary Transcription Datasets

| Dataset | Size | Content | Annotations | Use For |
|---------|------|---------|------------|---------|
| **MAESTRO v3** | 200+ hours | Real piano performances | Note-level MIDI (onset, offset, pitch, velocity) + pedal | Piano transcription baseline |
| **Slakh2100** | 145 hours, 2100 tracks | Synthesized multi-instrument | Per-stem MIDI, 34 instrument classes, 187 patches | Multi-instrument transcription |
| **MusicNet** | 330 recordings | Classical chamber music | 1M+ note annotations (instrument, pitch, timing, metrical position) | Multi-instrument, ~4% label error rate |
| **GiantMIDI-Piano** | 10,855 pieces, 38.7M notes | Solo piano (transcribed from audio) | Onset, offset, velocity | Large-scale piano pretraining |
| **MAPS** | 31 hours | Piano (synthesized + real) | Note-level MIDI | Piano evaluation, cross-domain |
| **URMP** | 44 pieces | Chamber music (real recordings) | Per-instrument audio + MIDI | Multi-instrument evaluation |
| **MIR-ST500** | 500 clips | Singing voice | Note-level pitch + timing | Vocal transcription |
| **RWC-Pop** | 100 songs | Japanese pop music | Beat, chord, instrument annotations | Real-world evaluation |

### 6.2 Stem Separation Datasets

| Dataset | Size | Use For |
|---------|------|---------|
| **MUSDB18HQ** | 150 tracks | Stem separation training/eval |
| **MUSDB18** | 150 tracks | Standard benchmark (compressed) |

### 6.3 Potential New Datasets for MIDIForge

- **Suno-generated corpus:** Self-created dataset of AI music + Suno MIDI exports (Idea A)
- **Lakh MIDI Dataset:** 176,581 unique MIDI files — useful for symbolic music pretraining
- **FMA (Free Music Archive):** 8,000+ hours Creative Commons audio (used for MusicFM pretraining)

---

## 7. Feasibility Assessment

### For a 3-5 Person Team, 3-6 Months

#### Month 1-2: Foundation (HIGH confidence)
- Set up YourMT3+ training pipeline on 2-4 A100 GPUs
- Implement BS-RoFormer stem separation preprocessing
- Build evaluation framework: F1 on MAESTRO, Slakh2100, plus new AI-audio test set
- Generate Suno corpus (5,000+ songs) with MIDI exports
- **Deliverable:** Baseline system: stem separation -> YourMT3+ -> raw MIDI

#### Month 2-3: Domain Adaptation (HIGH confidence)
- Fine-tune YourMT3+ on Suno audio with noisy MIDI labels (Idea A)
- Implement text-prompt conditioning (Idea D)
- Ensemble pipeline with per-stem specialized models (Idea F)
- **Deliverable:** Domain-adapted transcription with +10-15 F1 on AI audio

#### Month 3-4: Expression Layer (MEDIUM confidence)
- Integrate score-informed velocity refinement
- Add pitch bend extraction using ViolinDiff-inspired approach for non-piano stems
- Pedal detection for piano stems
- **Deliverable:** Expressive MIDI with velocity + basic pitch bends + pedal

#### Month 4-6: Refinement (MEDIUM-LOW confidence)
- Iterative transcription-synthesis refinement loop (Idea E)
- CC message estimation (expression, modulation)
- Articulation classification
- End-to-end pipeline optimization
- **Deliverable:** Full pipeline: Suno/Udio audio -> expressive multi-instrument MIDI -> VSTi render

### Resource Requirements
- **Compute:** 2-4 NVIDIA A100 GPUs (or equivalent cloud budget ~$10-20K/month)
- **Suno API credits:** ~$500-1000 for corpus generation
- **Personnel:** 2 ML engineers (transcription models), 1 audio DSP engineer (stem separation + expression), 1 systems engineer (pipeline), 1 evaluation/QA

### Expected Performance (Realistic)
- **Note-level accuracy on Suno piano:** 85-90% F1
- **Note-level accuracy on Suno full mix:** 65-75% F1
- **Velocity accuracy:** MAE < 15 (on 0-127 scale)
- **Pitch bend coverage:** Reliable for monophonic instruments, limited for polyphonic
- **Overall VSTi re-render quality:** Recognizable and musically coherent, but not indistinguishable from original

---

## 8. Honest Weaknesses and Fundamental Limits

### 8.1 The Irreducible Transcription Ceiling

**Audio -> MIDI is an ill-posed inverse problem.** Multiple MIDI configurations can produce identical or near-identical audio. A sustained string pad could be one long note or many overlapping short notes. A rich piano chord in reverb makes individual note detection fundamentally ambiguous. No amount of model improvement can overcome information that simply isn't in the audio.

### 8.2 The Expression Fidelity Gap

Even perfect note transcription leaves a **massive gap** in musical expression:

- **CC messages are invisible in audio.** You cannot determine from audio whether a violinist achieved a crescendo via CC11 (expression), CC1 (modulation), or velocity changes — these produce subtly different results in VSTi but sound similar in recordings.
- **Articulation is synthesizer-dependent.** A staccato note in a VSTi is triggered by keyswitches or short note durations — determining which from audio is impossible without knowing the target VSTi.
- **The rendering target matters.** MIDI that sounds great in one VSTi may sound terrible in another. The same "piano velocity 80" means different things in Pianoteq vs. Kontakt vs. Spitfire.

### 8.3 AI Audio Is Not Real Audio

Transcription models trained on real recordings or standard synthesis will always have a **domain gap** with AI-generated audio. AI music has:

- No physical instrument constraints (impossible intervals, inhuman speed)
- Blended timbres that don't map to single MIDI instruments
- Non-standard mixing (AI "knows" nothing about audio engineering conventions)
- Temporal inconsistencies (AI may change tempo/key subtly within sections)

### 8.4 The Pop/Complex Music Problem

YourMT3+'s **<10% F1 on non-primary instruments in RWC-Pop** is sobering. Most Suno/Udio output is pop/rock/electronic — exactly the genres where current transcription fails hardest. Classical chamber music (the focus of most benchmarks) is a much easier domain.

### 8.5 Drum Transcription

Drum/percussion transcription to useful MIDI remains particularly hard because:
- Drum sounds are broadband (noise-like, not pitched)
- Drum kits vary enormously between songs
- AI-generated drums often use layered, processed sounds that don't map to standard GM drum maps

### 8.6 What Might Fail Completely

1. **Polyphonic pitch bends for non-piano instruments** — insufficient data and fundamentally ambiguous
2. **Accurate CC message recovery** — not enough information in audio
3. **Drum articulation mapping** — ghost notes, flams, rolls are very hard to detect
4. **Matching the "feel" of AI-generated music** — even perfect notes won't capture the sonic character
5. **Real-time processing** — current SOTA models are far from real-time on consumer hardware

### 8.7 The Philosophical Limit

Ultimately, MIDIForge is trying to reverse-engineer a lossy, one-way process. Suno generates audio, not MIDI. Converting that audio back to MIDI and then re-rendering through VSTi involves **two lossy transformations** in series. The result will always be an approximation — the question is whether that approximation is useful enough for practical purposes (remixing, arrangement, re-instrumentation).

**My assessment: Yes, for creative/production purposes, even imperfect transcription is enormously valuable.** But expectations must be set: this is a "getting 80% of the way there" tool, not a "bit-perfect reconstruction" system.

---

## Summary of Key Recommendations

1. **Start with YourMT3+ + MusicFM encoder** as the base transcription model
2. **BS-RoFormer for stem separation** as mandatory preprocessing
3. **Fine-tune on Suno audio with noisy MIDI labels** (highest-impact single intervention)
4. **Text-prompt conditioning** for instrument/genre priors (easy win)
5. **Score-informed velocity refinement** for dynamics
6. **Ensemble multiple models** for robustness
7. **Focus on piano and vocals first** (highest accuracy), then expand
8. **Build a Suno-specific evaluation set** — existing benchmarks don't measure what matters for MIDIForge
