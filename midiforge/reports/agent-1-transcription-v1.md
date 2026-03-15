# MIDIForge: Transcription Scout Report (Agent 1)
**Date:** 2026-03-16
**Objective:** Convert AI-generated music (Suno, Udio) into precise MIDI for VSTi re-rendering

---

## 1. State of the Art: Multi-Instrument Transcription Models (2024-2026)

### 1.1 MT3 (Google Magenta, 2021)

The foundational multi-task multitrack music transcription model using a T5-like encoder-decoder Transformer. Processes mel spectrograms and autoregressively decodes MIDI-like token sequences.

**Benchmark F1 Scores (Note Onset F1):**
- MAESTRO v3 (Piano): **94.86%**
- Slakh2100 (Multi-instrument): **75.20%** (instrument-agnostic onset)
- Slakh2100 (Multi F1, stricter): **57.69%**
- GuitarSet: **89.10%**

**Strengths:** Unified architecture for multi-instrument, multi-task transcription.
**Weaknesses:** Struggles with polyphony, limited to ~6s context, no expression parameters.

- Paper: [MT3: Multi-Task Multitrack Music Transcription](https://arxiv.org/abs/2111.03017)
- Repo: [github.com/magenta/mt3](https://github.com/magenta/mt3)

### 1.2 YourMT3+ (Chang et al., 2024)

The current state-of-the-art for multi-instrument AMT. Extends MT3 with:
- **Hierarchical attention transformer** in time-frequency domain
- **Mixture of Experts (MoE)** in the encoder
- **Multi-channel decoding** for incomplete annotations
- **Intra- and cross-stem augmentation** for dataset mixing
- Direct vocal transcription (no separation pre-processor needed)

**Benchmark F1 Scores (Note Onset F1):**

| Dataset | MT3 | YourMT3+ | Improvement |
|---------|-----|----------|-------------|
| MAESTRO v3 (Piano) | 94.86% | **96.98%** | +2.12 |
| MAPS (Unseen Piano) | 80.62% | **87.73%** | +7.11 |
| Slakh2100 (Onset) | 75.20% | **84.56%** | +9.36 |
| Slakh2100 (Multi F1) | 57.69% | **74.84%** | +17.15 |
| GuitarSet | 89.10% | **91.65%** | +2.55 |
| MusicNet Extended | N/A | **91.32%** | - |
| MIR-ST500 (Singing) | - | **71.07%** | - |

**Ablation contributions (on Slakh):** Cross-stem augmentation +4.0pp, Intra-stem +4.8pp, Multi-decoder +1.8pp, MoE +1.5pp. Parameter increase: <2.5% over MT3.

- Paper: [YourMT3+: Multi-instrument Music Transcription](https://arxiv.org/abs/2407.04822)
- Repo: [github.com/mimbres/YourMT3](https://github.com/mimbres/YourMT3)
- Proceedings: [IEEE MLSP 2024](http://eecs.qmul.ac.uk/~simond/pub/2024/ChangEtAl-MLSP-2024.pdf)

### 1.3 MusicFM (ICASSP 2024)

A foundation model for music informatics using BEST-RQ self-supervised training. Acts as a **generic booster** for downstream tasks.

- When integrated with YourMT3+, extends encoder to longer, richer contexts while maintaining competitive accuracy
- Particularly valuable in **data-scarce settings**: hierarchical intermediate features substantially improve transcription, tagging, separation, and mixing
- Slakh2100 multi-instrument F-measure with MusicFM + multi-decoder: **0.83**

- Paper: [Music Foundation Model as Generic Booster](https://arxiv.org/abs/2411.01135)
- Repo: [github.com/minzwon/musicfm](https://github.com/minzwon/musicfm)

### 1.4 Basic Pitch (Spotify)

Lightweight CNN-based audio-to-MIDI converter. **Key advantage: built-in pitch bend detection.**

- GuitarSet Note F-measure (no offset): **79%**
- Vocal datasets frame accuracy: ~**63%**
- Runs in real-time, available as Python library, JS, and CLI
- NeuralNote is a DAW plugin wrapper using Basic Pitch's model via RTNeural + ONNXRuntime

- Repo: [github.com/spotify/basic-pitch](https://github.com/spotify/basic-pitch)

### 1.5 Omnizart

General toolbox for AMT supporting piano, drums, vocals, chords, and beat tracking.

- MAESTRO piano note-level F1: **79.57%** (significantly below MT3/YourMT3+)
- Broad task coverage but lower accuracy on individual tasks
- Useful as a baseline and for drum transcription

- Paper: [Omnizart: A General Toolbox for AMT](https://ar5iv.labs.arxiv.org/html/2106.00497)
- Docs: [music-and-culture-technology-lab.github.io/omnizart-doc](https://music-and-culture-technology-lab.github.io/omnizart-doc/)

### 1.6 2025 AMT Challenge Results

Organized by AI4Musicians at IEEE ICME 2025:
- 8 teams submitted valid solutions; **2 outperformed MT3 baseline**
- New evaluation set: 76 pieces by 5 composers, including atonal works and rare instruments (bassoon, viola)
- Winning approaches extended MT3 with: self-supervised random projection quantizer, MoE routing, hierarchical TF attention, cross-dataset augmentation, auxiliary onset/offset losses
- Results presented at NeurIPS 2025 Workshop on AI for Music

- Challenge: [ai4musicians.org/transcription/2025transcription.html](https://ai4musicians.org/transcription/2025transcription.html)
- Paper: [Advancing Multi-Instrument Music Transcription](https://openreview.net/forum?id=NG187AZ71W)
- Leaderboard: [ai4musicians.org/transcription/leaderboard.html](https://ai4musicians.org/transcription/leaderboard.html)

---

## 2. Stem Separation as Preprocessing

### 2.1 Available Models

**Demucs / HT-Demucs (Meta AI)**
- State-of-the-art discriminative separator
- 4-stem (vocals, drums, bass, other): SDR **9.00 dB** on MUSDB HQ
- With sparse attention + per-source fine-tuning: SDR **9.20 dB**
- 6-stem variant adds guitar and piano
- HT-Demucs processes up to 12.2s segments using Locally Sensitive Hashing sparse attention
- Repo: [github.com/facebookresearch/demucs](https://github.com/facebookresearch/demucs)

**Suno Stem Separation (12-stem)**
- Available via Suno Studio (Premier plan, $30/month)
- Exports up to **12 individual WAV stems**: vocals, kick, bass, drums, synths, etc.
- All time-aligned, exported as high-quality WAV
- **Quality concern:** Significant crossover/bleed between stems. Drum audio bleeds into bass, faint vocals on instrument tracks. Not clean enough for professional mixing.

**Diff-DMX (Diffusion-based)**
- Formulates separation as a **conditional generation problem** rather than masking
- Resynthesizes stems from scratch conditioned on the mixture
- Variants: Diff-DMX-RT-musdb, Diff-DMX-extra, Diff-DMX-RT-extra
- Competitive with HT-Demucs while being the second-lightest generative system
- Mathematically guarantees mixture consistency
- Represents the bleeding edge: separation as generation, not masking

**Stem-Agnostic Single-Decoder (2024)**
- Single decoder for arbitrary number of stems beyond 4
- Paper: [arxiv.org/abs/2406.18747](https://arxiv.org/abs/2406.18747)

### 2.2 Quantified Improvement from Separation

Direct quantification of "separation then transcribe" vs. "transcribe mixture" is surprisingly sparse in the literature. However:

- **YourMT3+'s cross-stem augmentation** provides +4.0pp F1 improvement by training with separated stems, suggesting separation-aware training is valuable
- **Ensemble approaches** achieve SNR of 13.66 dB (vocals), 12.59 dB (bass), 12.45 dB (drums) -- these cleaner signals should improve per-instrument transcription
- **Music.AI** reports stem separation SDR 15.8% higher than nearest competitor
- **Lucas-Dunker/Stem-Separator-AMT** (GitHub) demonstrates an end-to-end pipeline using spectrogram masking + DNNs for separation followed by MIDI transcription

**Practical recommendation:** Separation is almost certainly beneficial for AI-generated music, where instruments are blended in non-physical ways. A pipeline of Demucs/HT-Demucs -> per-stem transcription -> merge is likely to outperform direct mixture transcription, especially for bass and drums.

---

## 3. The Expression Gap

This is the **critical bottleneck** for MIDIForge. Current transcription models output note-on/off + velocity at best. Real musical expression requires pitch bends, dynamics curves, articulations, CC messages, and pedal data.

### 3.1 What's Missing in Standard Transcription Output

| Expression Parameter | MIDI Representation | Current AMT Support |
|---------------------|---------------------|---------------------|
| Note onset/offset | Note On/Off | Good (F1 ~85-97%) |
| Velocity (dynamics) | Velocity (0-127) | Moderate (~80% F1 with offset+vel) |
| Pitch bend | 14-bit PB messages | Basic Pitch only (coarse) |
| Vibrato | Pitch bend sequences | Not supported |
| Sustain pedal | CC64 | Some piano models |
| Expression | CC11 | Not supported |
| Modulation | CC1 | Not supported |
| Articulation | Note length + velocity curves | Not supported |
| MPE per-note expression | MPE messages | Not supported |

### 3.2 Key Research on Expression

**DiffVel (2024)**
- Diffusion-based model for **note-level MIDI velocity estimation** for piano
- Double conditioning: audio + score information
- Extends DiffRoll architecture with noise removal post-processing
- Addresses the gap between note detection and expressive velocity assignment
- Paper: [DiffVel on ResearchGate](https://www.researchgate.net/publication/396400325)

**ViolinDiff (ICASSP 2025)**
- Two-stage diffusion framework for **pitch bend estimation** in violin
- Stage 1: Estimates F0 contour as pitch bend information from MIDI
- Stage 2: Generates mel spectrogram incorporating expressive details
- Demonstrates that pitch bend conditioning dramatically improves synthesis realism
- Repo: [github.com/daewoung/ViolinDiff](https://github.com/daewoung/ViolinDiff)

**Score-Informed Transformer for Velocity Refinement (2025)**
- Modular Transformer correction module attached to existing AMT velocity branches
- Predicts bounded residual updates on score onset tokens
- Consistent improvements across HPT, HPPNet, DynEst backbones
- State-of-the-art velocity estimation on SMD; only +1M parameters
- Strong cross-dataset generalization (MAESTRO -> SMD, MAPS)
- Paper: [arxiv.org/abs/2508.07757](https://arxiv.org/abs/2508.07757)

**Pianist Transformer (2025)**
- Expressive piano performance modeling
- Paper: [arxiv.org/abs/2512.02652](https://arxiv.org/abs/2512.02652)

**MAJL: Model-Agnostic Joint Learning (ACM MM 2024)**
- Joint framework for source separation AND pitch estimation
- Demonstrates that jointly optimizing both tasks improves each
- Paper: [ACM DL](https://dl.acm.org/doi/10.1145/3664647.3680985)

### 3.3 Assessment

The expression gap is **partially addressable** with current research:
- **Velocity:** DiffVel + Score-Informed Transformer can post-process AMT output to refine velocity with good accuracy
- **Pitch bend:** Basic Pitch provides coarse pitch bend; ViolinDiff's approach could be adapted for estimation from audio
- **Pedal:** Piano-specific models handle sustain pedal reasonably well
- **CC messages, modulation, articulation:** Essentially unsolved for general-purpose AMT. These would need to be estimated heuristically or via instrument-specific models.

---

## 4. AI-Audio-Specific Challenges

### 4.1 Characteristics of AI-Generated Audio

AI-generated music (Suno, Udio) has unique properties that affect transcription:

1. **Compression artifacts**: Output is typically 128-192 kbps MP3. Models trained on compressed audio learn to replicate MP3 artifacts. This creates spectral smearing that confuses pitch detection.

2. **Non-physical instrument blending**: AI doesn't respect physical constraints of instruments. Notes may have impossible sustain, attack characteristics, or frequency ranges for the nominal instrument.

3. **Harmonic inconsistencies**: AI occasionally produces non-idiomatic intervals, modal interchange, altered extensions that may be poorly labeled or inconsistent.

4. **Synthetic timbre artifacts**: AI audio occupies a different distribution than natural recordings. Models trained on MAESTRO/Slakh may show domain gap.

5. **Polyphonic density**: AI generators tend to produce denser arrangements than typical human performances, with more overlapping voices.

6. **Rhythm quantization**: AI music often has more "perfect" timing than human performance, which could actually help transcription but may mask expression.

### 4.2 Artifact Removal Tools

| Tool | Capability | Relevance |
|------|-----------|-----------|
| **Neural Analog** | MP3 upscaling, clipping removal, compression artifact removal | High - restore lost frequencies from AI MP3 output |
| **iZotope RX** | Spectral editing + deep learning, 30-50 dB noise reduction | High - surgical artifact removal |
| **DeepFilterNet 3** | Real-time denoising, PESQ 3.5-4.0+ | Medium - primarily speech-focused |
| **Demucs** | Source separation as preprocessing | High - isolate instruments before transcription |
| **SAM Audio** | High-quality stem extraction optimized for AI audio | High - specifically designed for Suno/AI output |
| **RipsX DAW PRO** | AI-generated music analysis and stem separation | Medium - workflow tool |

### 4.3 Domain Gap Problem

The most fundamental challenge: **transcription models trained on real recordings may underperform on AI-generated audio.** The annotation-free transcription work (see Section 5) addresses this through domain adaptation, but the AI-audio domain is largely unexplored as a target domain.

---

## 5. Radical Ideas

### 5.1 Fine-Tune on Suno Output Using Suno's Own MIDI Export as Noisy Ground Truth

**Concept:** Suno Studio exports MIDI from its generated audio (available for melodic stems). Use this as noisy supervision to fine-tune a transcription model on AI-generated audio.

**Feasibility:** HIGH. This is directly actionable:
1. Generate a large corpus of Suno songs across genres
2. Export both audio stems and MIDI from Suno Studio
3. Align MIDI to audio (Suno provides time-aligned exports)
4. Fine-tune YourMT3+ on this data, treating Suno MIDI as noisy labels
5. Use **noise-robust training** techniques (e.g., symmetric cross-entropy, co-teaching) to handle label noise

**Evidence:** The annotation-free AMT work (Kwon et al., 2024) achieved competitive results using synthetic data + domain confusion:
- GuitarSet: F1 0.77
- MAESTRO: F1 0.57
- Phenicx (orchestra): F1 0.74
- Slakh (mixture): F1 0.57
All achieved with ZERO real annotations. Suno's own MIDI, while noisy, is a much stronger signal.

**Risk:** Suno's MIDI export quality is unknown and likely varies by instrument. Need to quantify noise level first.

### 5.2 Use AI Generator's Internal Representations Instead of Transcribing Audio

**Concept:** Rather than transcribing the final audio waveform, extract symbolic information from the AI model's internal latent representations.

**Approaches:**
- **If API/model access exists:** Probe intermediate layers of the generation model for note-level information. Music VAE-style models have a latent space that encodes musical structure.
- **Reverse engineering:** Analyze Suno/Udio's architecture (if published or leaked) to identify layers where symbolic information is most accessible.
- **Distillation:** Train a lightweight model to predict MIDI from features extracted at various points in the generation pipeline.
- **Open-source proxy:** Use MusicGen or Stable Audio as proxy generators to develop the methodology, then adapt when/if Suno opens up.

**Feasibility:** LOW-MEDIUM. Suno and Udio are closed-source. However:
- Suno's MIDI export feature suggests they have internal symbolic representations
- Open-source generators could serve as proxies for research
- If any AI music generator publishes an API with intermediate outputs, this becomes immediately viable

### 5.3 Joint Transcription + Expression Model

**Concept:** Instead of separate note detection and expression estimation, train a single end-to-end model that outputs full MIDI with velocity, pitch bend, and CC messages.

**Architecture idea:**
- Encoder: Mel spectrogram -> hierarchical attention (YourMT3+ style)
- Decoder heads: (1) Note sequence, (2) Per-note velocity via DiffVel-style diffusion, (3) Continuous pitch bend contour, (4) CC parameter curves
- Training: Multi-task loss with MAESTRO (notes + velocity + pedal) + synthetic data for pitch bends

**Evidence:** MAJL (2024) shows joint separation + pitch estimation improves both tasks. The Score-Informed Transformer (2025) shows that score context improves velocity estimation. A fully joint model should capture correlations between notes and their expression.

**Feasibility:** MEDIUM. Requires significant engineering but builds on existing components.

### 5.4 Text Prompt Conditioning for Better Transcription

**Concept:** Use the original text prompt given to Suno/Udio as additional context for transcription. If you know the genre, instrumentation, and style, transcription can be more informed.

**Implementation:**
- Extend YourMT3+ with a text encoder (e.g., CLIP or T5) that conditions the transcription decoder
- Input: mel spectrogram + text prompt ("upbeat jazz piano trio with walking bass")
- The model learns instrument priors, style-specific articulation patterns, and harmonic expectations from the text

**Evidence:** MidiCaps (2024) provides 168K MIDI files with text captions -- directly usable for training. MIDI-LLaMA (2026) demonstrates instruction-following multimodal LLMs for symbolic music understanding. Text conditioning has proven transformative in image generation and could similarly help resolve transcription ambiguities.

**Feasibility:** MEDIUM-HIGH. MidiCaps provides training data; text conditioning is well-understood in other domains.

### 5.5 Adversarial Domain Adaptation for AI Audio (Original)

**Concept:** Directly adapt the annotation-free AMT approach (Kwon et al., 2024) to the AI-audio domain. Use paired MIDI-audio from synthesizers as the source domain and AI-generated audio as the unlabeled target domain.

**Pipeline:**
1. Pre-train transcription model on synthetic data (render MIDI through high-quality VSTs)
2. Apply adversarial domain confusion between synthetic VST audio and Suno/Udio output
3. The encoder learns domain-invariant features that work for both clean synthetic and AI-generated audio

**Key insight:** This requires NO labeled AI-audio data. The domain confusion forces the model to ignore AI-specific artifacts and focus on musically meaningful features.

**Technical detail from Kwon et al.:** A 3-layer fully-connected discriminator learns to distinguish domains while the encoder is trained to confuse it. They blend timbres using Tmain + alpha*Tsub (alpha randomized 0-2) for variation.

**Feasibility:** HIGH. All components exist. The main question is whether the domain gap between VST renders and AI audio is small enough for adversarial alignment to bridge.

### 5.6 Iterative Refinement with Audio Re-synthesis Feedback Loop (Original)

**Concept:** Transcribe -> render MIDI through VSTi -> compare rendered audio to original -> refine transcription. Use the audio similarity as a reward signal.

**Pipeline:**
1. Initial transcription via YourMT3+
2. Render MIDI through target VSTi
3. Compute multi-scale spectral loss between original and rendered audio
4. Use gradient-based or RL-based optimization to adjust MIDI parameters (velocity, pitch bend, CC) to minimize the loss
5. Iterate until convergence

**Evidence:** This is analogous to "analysis by synthesis" in speech processing. ViolinDiff's two-stage approach (MIDI -> pitch bend -> audio) provides a differentiable path from MIDI parameters to audio that could enable gradient-based refinement.

**Feasibility:** MEDIUM. The VSTi rendering step is typically non-differentiable, but differentiable synthesizers (DDSP, SynthAX) could serve as proxies during optimization.

### 5.7 Crowdsourced Correction with Active Learning (Original)

**Concept:** Deploy an initial transcription system, let users correct errors, and use the corrections to continuously improve the model.

**Pipeline:**
1. Transcribe AI-generated songs with best available model
2. Present transcription in a DAW-like interface for user correction
3. Use active learning to identify the most informative corrections (highest model uncertainty)
4. Fine-tune on corrected examples

**Feasibility:** HIGH for the pipeline, but requires user base and careful UX design.

---

## 6. Datasets

### 6.1 Core Datasets for Training

| Dataset | Size | Content | Alignment | Use Case |
|---------|------|---------|-----------|----------|
| **MAESTRO v3** | 200+ hrs | Classical piano | High-precision MIDI from Disklavier | Piano transcription gold standard |
| **Slakh2100** | 145 hrs | 2100 multi-track songs, 187 patches, 34 instrument classes | Synthesized from MIDI (perfect alignment) | Multi-instrument training |
| **MusicNet** | 34 hrs | Classical chamber music | DTW-aligned (noisier) | Multi-instrument evaluation |
| **GiantMIDI-Piano** | 7,236 works, 1,787 composers | Classical piano (auto-transcribed from YouTube) | Auto-transcribed (noisy) | Large-scale piano pre-training |
| **Lakh MIDI** | 176,581 MIDI files | Mixed genres, programmatic + performed | 45,129 matched to Million Song Dataset | Pre-training, synthetic data generation |
| **GuitarSet** | 30 mins | Solo guitar | Clean annotation | Guitar transcription |
| **MidiCaps** | 168,407 MIDI files with text captions | Multi-genre, multi-instrument | N/A (symbolic only) | Text-conditioned training |
| **NSynth** | 1,006 timbres, 11 instruments | Single notes | Perfect | Synthetic data generation |

### 6.2 Potential New Datasets for MIDIForge

| Source | Content | Feasibility |
|--------|---------|-------------|
| **Suno Studio exports** | AI-generated audio + noisy MIDI | HIGH - automate with Suno API |
| **Udio exports** | AI-generated audio | MEDIUM - no MIDI export currently |
| **VST-rendered Slakh/Lakh** | High-quality synthesized audio from MIDI | HIGH - render through target VSTis |
| **CocoChorales** | Synthetic 4-part chorales | MEDIUM - niche but clean |

### 6.3 Dataset Gaps

- **No large-scale AI-generated music dataset with ground truth MIDI** exists. Creating one via Suno's MIDI export is the most promising path.
- **Expression data is scarce.** MAESTRO has velocity + pedal for piano only. No dataset provides multi-instrument pitch bend, CC, or articulation ground truth at scale.
- **MusicNet's DTW alignment is imperfect**, causing training noise for models that need precise onset/offset labels.

---

## 7. Feasibility Assessment (3-5 person team, 3-6 months)

### Phase 1: Foundation (Month 1-2)

| Task | Effort | Risk |
|------|--------|------|
| Set up YourMT3+ training infrastructure | 2 weeks | Low |
| Build Suno data collection pipeline (generate songs, export stems + MIDI) | 2 weeks | Low |
| Evaluate baseline: YourMT3+ on Suno audio (zero-shot) | 1 week | Low |
| Evaluate baseline: Demucs separation -> per-stem YourMT3+ | 1 week | Low |
| Quantify Suno MIDI export quality vs. manual annotation | 2 weeks | Medium |

### Phase 2: Core Development (Month 2-4)

| Task | Effort | Risk |
|------|--------|------|
| Fine-tune YourMT3+ on Suno data with noise-robust training | 3 weeks | Medium |
| Implement adversarial domain adaptation for AI audio | 3 weeks | Medium |
| Add text prompt conditioning to transcription model | 3 weeks | Medium-High |
| Integrate DiffVel-style velocity refinement module | 2 weeks | Low |
| Implement pitch bend estimation (adapted from Basic Pitch / ViolinDiff) | 3 weeks | Medium |

### Phase 3: Expression & Polish (Month 4-6)

| Task | Effort | Risk |
|------|--------|------|
| Build re-synthesis feedback loop for MIDI refinement | 4 weeks | High |
| Implement CC estimation heuristics per instrument | 2 weeks | Medium |
| End-to-end pipeline integration and testing | 2 weeks | Low |
| User evaluation study | 2 weeks | Low |

### What's Achievable in 6 Months

**Realistic deliverable:** A pipeline that:
1. Takes AI-generated audio (Suno/Udio)
2. Separates into stems via Demucs
3. Transcribes each stem with a fine-tuned YourMT3+ (adapted to AI audio domain)
4. Produces MIDI with notes + velocity + basic pitch bend
5. Optionally conditions on text prompt for better instrument/style priors

**Expected accuracy:** Note onset F1 of **80-90%** on AI-generated music (vs. ~75% for zero-shot MT3 on real-world multi-instrument). Velocity accuracy substantially improved over baseline via score-informed refinement.

**What likely won't be ready in 6 months:** Full CC message estimation, per-note MPE expression, and the analysis-by-synthesis feedback loop. These require longer research timelines.

---

## 8. Honest Weaknesses and Fundamental Limits

### 8.1 Fundamental Limits of Audio-to-MIDI

1. **Information loss is irreversible.** Audio is a lossy representation of musical intent. Multiple MIDI configurations can produce identical audio. The mapping from audio to MIDI is fundamentally many-to-one, meaning perfect transcription is theoretically impossible.

2. **AI audio compounds the ambiguity.** AI generators don't "play notes" -- they generate waveforms that sound like notes. The concept of a "correct MIDI transcription" is philosophically fuzzy for audio that was never generated from MIDI.

3. **Expression parameters are severely underdetermined.** A given audio spectrum could result from many combinations of velocity, pitch bend, modulation, and effects. Without instrument-specific models and priors, CC estimation will always be approximate.

4. **Polyphonic transcription hits a complexity ceiling.** Dense AI arrangements with 6+ simultaneous voices remain extremely challenging. Even YourMT3+ drops from ~97% (piano solo) to ~75% (multi-instrument) F1.

### 8.2 Practical Risks

5. **Suno/Udio output quality may degrade or change.** Model updates could shift the audio distribution, requiring re-training. The approach is fragile to upstream changes.

6. **VSTi re-rendering fidelity gap.** Even perfect MIDI won't sound identical to the original AI audio when rendered through VSTis. Users may have unrealistic expectations about the match between original and re-rendered audio.

7. **Copyright and legal ambiguity.** The legal status of transcribing AI-generated music for re-rendering is evolving. This could affect commercial viability.

8. **Evaluation is hard.** There's no standard benchmark for AI-audio transcription quality. F1 scores on MAESTRO/Slakh don't predict real-world performance on Suno output. Building a reliable evaluation framework is itself a significant effort.

### 8.3 Where It Might Fail

- **Dense electronic/EDM tracks**: Heavily synthesized sounds with no clear "note" boundaries will confuse onset detection
- **Vocal transcription**: Converting AI vocals to MIDI is inherently lossy -- vibrato, breath, and timbral nuance are extremely hard to parameterize
- **Sound design elements**: Risers, sweeps, and textural pads don't map to discrete MIDI notes
- **Drum programming**: While onset detection may work, mapping to specific GM drum MIDI numbers across AI-generated timbres is a classification challenge
- **Microtuning and non-12TET**: Some AI outputs may not conform to standard tuning, creating systematic pitch errors in MIDI quantized to semitones + pitch bend

---

## Summary Table: Model Comparison

| Model | Type | Multi-instrument | Expression | Real-time | Open Source |
|-------|------|-----------------|------------|-----------|-------------|
| MT3 | Seq2Seq Transformer | Yes | Velocity only | No | Yes |
| YourMT3+ | Enhanced MT3 | Yes (best) | Velocity only | No | Yes |
| MusicFM | Foundation Model | Yes (via downstream) | No | No | Yes |
| Basic Pitch | Lightweight CNN | Limited | Pitch bend + velocity | Yes | Yes |
| Omnizart | Multi-task toolkit | Yes | Limited | No | Yes |
| DiffVel | Diffusion | Piano only | Velocity (refined) | No | Partial |

## Recommended Architecture for MIDIForge

```
AI Audio (Suno/Udio MP3)
    |
    v
[Audio Enhancement] -- Neural Analog / iZotope (remove MP3 artifacts)
    |
    v
[Stem Separation] -- HT-Demucs (6-stem) or Suno 12-stem export
    |
    v
[Per-Stem Transcription] -- Fine-tuned YourMT3+ (domain-adapted for AI audio)
    |                        + Text prompt conditioning (optional)
    v
[Expression Refinement] -- DiffVel (velocity) + Basic Pitch (pitch bend)
    |                       + Score-Informed Transformer
    v
[MIDI Assembly] -- Merge per-stem MIDI + expression parameters
    |
    v
[Re-synthesis Verification] -- Render through VSTi, compare spectral similarity
    |
    v
[Output] -- Multi-track MIDI with notes, velocity, pitch bend, basic CC
```

---

## Key References

1. Gardner et al. (2021). [MT3: Multi-Task Multitrack Music Transcription](https://arxiv.org/abs/2111.03017)
2. Chang et al. (2024). [YourMT3+: Multi-instrument Music Transcription](https://arxiv.org/abs/2407.04822)
3. Won et al. (2024). [MusicFM: A Foundation Model for Music Informatics](https://github.com/minzwon/musicfm)
4. Won et al. (2024). [Music Foundation Model as Generic Booster](https://arxiv.org/abs/2411.01135)
5. Bittner et al. (2022). [Basic Pitch: A Lightweight Audio-to-MIDI Converter](https://github.com/spotify/basic-pitch)
6. Wu et al. (2021). [Omnizart: A General Toolbox for AMT](https://ar5iv.labs.arxiv.org/html/2106.00497)
7. Defossez et al. (2023). [Hybrid Transformers for Music Source Separation](https://github.com/facebookresearch/demucs)
8. DiffVel (2024). [Note-Level MIDI Velocity Estimation via Diffusion](https://www.researchgate.net/publication/396400325)
9. Kim et al. (2025). [ViolinDiff: Expressive Violin Synthesis with Pitch Bend](https://arxiv.org/abs/2409.12477) / [GitHub](https://github.com/daewoung/ViolinDiff)
10. Score-Informed Transformer (2025). [Refining MIDI Velocity in AMT](https://arxiv.org/abs/2508.07757)
11. Kwon et al. (2024). [Annotation-free AMT with Synthetic Data](https://arxiv.org/abs/2312.10402)
12. Multi-Source Diffusion Models (2023). [Simultaneous Generation and Separation](https://arxiv.org/abs/2302.02257)
13. Melechovsky et al. (2024). [MidiCaps: Large-scale MIDI with Text Captions](https://arxiv.org/abs/2406.02255)
14. MIDI-LLaMA (2026). [Instruction-Following Multimodal LLM for Symbolic Music](https://arxiv.org/abs/2601.21740)
15. 2025 AMT Challenge. [Advancing Multi-Instrument Music Transcription](https://openreview.net/forum?id=NG187AZ71W)
16. Hawthorne et al. (2019). [MAESTRO Dataset](https://magenta.withgoogle.com/datasets/maestro)
17. Manilow et al. (2019). [Slakh2100](https://zenodo.org/records/4599666)
18. Kong et al. (2020). [GiantMIDI-Piano](https://arxiv.org/abs/2010.07061)
19. Pianist Transformer (2025). [Towards Expressive Piano Performance](https://arxiv.org/abs/2512.02652)
20. MAJL (2024). [Model-Agnostic Joint Learning for Separation and Pitch](https://dl.acm.org/doi/10.1145/3664647.3680985)
