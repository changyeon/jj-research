# Agent 4 Report: Codec-Based Audio Token Editing for MIDIForge

**Hypothesis:** Instead of MIDI (which loses timbre/expression), edit learned discrete audio tokens directly.

**Date:** 2026-03-16

---

## 1. Neural Audio Codecs: State of the Art (2024-2026)

### 1.1 EnCodec (Meta, 2022-2023)

- **Architecture:** Convolutional encoder-decoder with Residual Vector Quantization (RVQ)
- **Specs:** 24kHz mono / 48kHz stereo, 1.5-24 kbps, multiple codebooks (typically 4-32)
- **Strengths:** Best overall reconstruction performance across SDR, SI-SNR, and perceptual metrics (VISQOL, SingMOS), especially at higher bitrates. The gold standard for music generation (used by MusicGen).
- **Weaknesses:** High token counts at quality bitrates; not designed for semantic disentanglement.
- **Repo:** [github.com/facebookresearch/encodec](https://github.com/facebookresearch/encodec)
- **Paper:** Defossez et al., "High Fidelity Neural Audio Compression" (2022)

### 1.2 DAC / Descript Audio Codec (Descript, 2023)

- **Architecture:** Similar convolutional encoder-decoder + RVQ, improved discriminators
- **Specs:** 44.1kHz, 8 kbps with 9 quantizers at 86 tokens/s per quantizer
- **Strengths:** High-fidelity music reconstruction, strong perceptual quality
- **Weaknesses:** Surprisingly poor time-domain metrics (negative SI-SNR in many settings); 900 tokens/second total across quantizers creates sequence length problems
- **Repo:** [github.com/descriptinc/descript-audio-codec](https://github.com/descriptinc/descript-audio-codec)
- **Paper:** Kumar et al., "High-Fidelity Audio Compression with Improved RVQGAN" (2023)

### 1.3 SpeechTokenizer (2023-2024)

- **Architecture:** RVQ with SSL distillation on first quantizer layer
- **Key Innovation:** First RVQ layer encodes semantic/phonetic content (distilled from HuBERT), remaining layers encode acoustic details (timbre, prosody)
- **Strengths:** Clean semantic-acoustic separation in RVQ hierarchy
- **Weaknesses:** Trained primarily on speech; not suitable for music
- **Paper:** Zhang et al., "SpeechTokenizer: Unified Speech Tokenizer for Speech LLMs" (2023)

### 1.4 Mimi (Kyutai, 2024)

- **Architecture:** Streaming convolutional encoder-decoder + 16-codebook RVQ at 12.5 Hz
- **Specs:** 1.1 kbps, 12 Hz frame rate, causal streaming
- **Key Innovation:** Dual token streams (semantic + acoustic) via distillation, designed for real-time dialogue (Moshi framework)
- **Strengths:** Extremely low latency; joint semantic-acoustic modeling
- **Weaknesses:** Trained on speech only; not applicable to music reconstruction
- **Repo:** [huggingface.co/kyutai/mimi](https://huggingface.co/kyutai/mimi)
- **Paper:** Defossez et al., "Moshi: a speech-text foundation model for real-time dialogue" (2024)

### 1.5 WavTokenizer (ICLR 2025)

- **Architecture:** Single quantizer with broader VQ space, extended contextual windows, multi-scale discriminator, inverse FFT structure
- **Specs:** 24kHz, 0.9 kbps, **single codebook** with only 40 or 75 tokens/second
- **Key Innovation:** Achieves SOTA reconstruction quality with a single quantizer, outperforming DAC at 9 kbps (10x compression advantage)
- **Strengths:** Dramatically reduced sequence lengths; rich semantic information inherently encoded; strong UTMOS scores
- **Weaknesses:** Reconstruction quality is weaker than multi-quantizer approaches when compared head-to-head on fine acoustic detail; reflects fundamental compression vs. fidelity tradeoff
- **Repo:** [github.com/jishengpeng/WavTokenizer](https://github.com/jishengpeng/WavTokenizer)
- **Paper:** Ji et al., "WavTokenizer: an Efficient Acoustic Discrete Codec Tokenizer for Audio Language Modeling" (ICLR 2025)

### 1.6 SemantiCodec (2024)

- **Architecture:** Dual-encoder (semantic encoder via AudioMAE + acoustic encoder) with diffusion-based decoder
- **Specs:** 0.31-1.43 kbps, 25/50/100 tokens per second
- **Key Innovation:** Ultra-low bitrate with semantic-first encoding; k-means clustering on AudioMAE features for semantic discretization
- **Strengths:** Significantly richer semantic information than all evaluated codecs even at extremely low bitrates; works across speech, music, and general sound
- **Weaknesses:** Diffusion decoder adds latency; lower acoustic fidelity at bottom bitrate
- **Demo:** [haoheliu.github.io/SemantiCodec](https://haoheliu.github.io/SemantiCodec/)
- **Paper:** Liu et al., "SemantiCodec: An Ultra Low Bitrate Semantic Audio Codec for General Sound" (2024), [arXiv:2405.00233](https://arxiv.org/abs/2405.00233)

### 1.7 DualCodec (Interspeech 2025)

- **Architecture:** Two encoding streams: SSL stream (semantic-rich RVQ-1) + waveform stream (DAC-based acoustic RVQ-rest)
- **Key Innovation:** Subtraction-based disentanglement: RVQ-1 feature is subtracted from waveform feature before computing RVQ-rest tokens
- **Strengths:** Superior MOS (3.94) and MUSHRA (83.5) scores; outperforms SpeechTokenizer and Mimi on TTS with better WER and speaker similarity
- **Paper:** Li et al., "DualCodec: A Low-Frame-Rate, Semantically-Enhanced Neural Audio Codec" (2025), [arXiv:2505.13000](https://arxiv.org/abs/2505.13000)
- **Demo:** [dualcodec.github.io](https://dualcodec.github.io/)

### 1.8 Emerging Codecs (2025-2026)

- **XY-Tokenizer:** Parallel semantic (Whisper-initialized) + acoustic streams with multi-task ASR/reconstruction losses. Speaker similarity 0.83, competitive with BigCodec. [arXiv:2506.23325](https://arxiv.org/abs/2506.23325)
- **DSA-Tokenizer:** Explicit disentanglement via ASR-supervised semantic tokens + mel-spectrogram acoustic tokens, with flow-matching hierarchical decoder for recombination. [arXiv:2601.09239](https://arxiv.org/abs/2601.09239)
- **UniCodec:** Built upon WavTokenizer, single domain-adaptive codebook. [ACL 2025](https://aclanthology.org/2025.acl-long.937.pdf)
- **SAC (Semantic-Acoustic Codec):** Dual-stream quantization combining semantic and acoustic pathways. [arXiv:2510.16841](https://arxiv.org/abs/2510.16841)

### 1.9 Music Reconstruction Quality Ceiling

**Key finding:** For music specifically, acoustic codecs (EnCodec, DAC) at higher bitrates (6-24 kbps) achieve the best reconstruction fidelity. Semantic-enhanced codecs (Mimi, SpeechTokenizer, DualCodec) are generally trained on speech and NOT evaluated on music. WavTokenizer handles music but with reduced fine detail. SemantiCodec is the only semantic codec explicitly trained on music, achieving reasonable quality at ultra-low bitrates.

**The ceiling:** At 24 kbps, EnCodec achieves near-transparent music reconstruction. At 6 kbps, perceptible but acceptable artifacts. Below 1 kbps, significant quality loss especially for complex polyphonic music with diverse timbres.

---

## 2. Audio Token Editing: Can We Meaningfully Edit Codec Tokens?

### 2.1 RVQ Layer Hierarchy: Structure vs. Detail

The RVQ architecture creates a natural hierarchy of information:

| Layer | Information Type | Editing Potential |
|-------|-----------------|-------------------|
| **RVQ-1 (coarsest)** | Structural/semantic content: pitch contour, phonetic identity, harmonic structure | **High**: Changing these tokens fundamentally alters what is being said/played |
| **RVQ 2-4** | Mid-level features: timbre characteristics, spectral envelope, prosody | **Medium**: Swapping these can transfer timbral quality while preserving structure |
| **RVQ 5+ (finest)** | Fine acoustic detail: noise characteristics, room acoustics, micro-dynamics | **Low-risk**: These can be regenerated or modified with minimal structural impact |

**Evidence from DualCodec:** The subtraction-based disentanglement (RVQ-1 semantic, RVQ-rest acoustic) demonstrates that layers can be independently manipulated. Changing RVQ-1 changes content; changing RVQ-rest changes quality/timbre.

**Evidence from SpeechTokenizer/Mimi:** SSL-distilled first layers vs. acoustic remaining layers confirm the hierarchy is real and exploitable.

### 2.2 Token-Based Audio Inpainting via Discrete Diffusion (July 2025)

**This is the closest existing work to "audio token surgery":**

- Applies discrete diffusion over WavTokenizer tokens for music inpainting
- Operates directly in discrete token space (not continuous latent)
- Achieves stable, semantically coherent restoration of gaps up to 750ms
- Uses derivative-based regularization for smooth temporal dynamics
- Span-based absorbing transitions for structured corruption during training
- Evaluated on MusicNet and MAESTRO datasets
- **Paper:** [arXiv:2507.08333](https://arxiv.org/abs/2507.08333) "Token-Based Audio Inpainting via Discrete Diffusion"

**Implications for MIDIForge:** This proves that discrete diffusion can generate musically coherent tokens to fill gaps. The same principle could be extended to *selective replacement* of token subsequences (e.g., replace a measure, alter an instrument's part).

### 2.3 MaskGCT: Masked Generation over Codec Tokens (ICLR 2025)

- Two-stage: predict semantic tokens from text, then predict acoustic tokens from semantic tokens
- Mask-and-predict paradigm: learns to infill masked tokens in parallel
- Achieves SOTA zero-shot TTS quality
- **Key insight for editing:** The mask-and-predict framework is inherently an editing framework. Mask the tokens you want to change, condition on the rest.
- **Paper:** [arXiv:2409.00750](https://arxiv.org/abs/2409.00750)
- **Code:** [github.com/open-mmlab/Amphion](https://github.com/open-mmlab/Amphion)

### 2.4 AUDIT: Instruction-Guided Audio Editing (NeurIPS 2023)

- Operates in latent diffusion space, not discrete tokens
- Supports adding, dropping, replacing, inpainting, and super-resolution
- Uses instruction text (not full output description) for editing guidance
- Learns to preserve unedited segments automatically
- **Paper:** [arXiv:2304.00830](https://arxiv.org/abs/2304.00830)
- **Demo:** [audit-demo.github.io](https://audit-demo.github.io/)

### 2.5 Current State of Token Surgery

**What works:**
- Inpainting short gaps (< 1 second) in token space
- Layer-wise manipulation (swap upper RVQ layers to change timbre)
- Masked prediction for parallel token generation
- Semantic/acoustic disentanglement for targeted edits

**What doesn't work (yet):**
- Long-range structural edits (changing song form) in token space
- Fine-grained pitch/rhythm editing at token level (tokens encode holistic spectral frames, not individual notes)
- Cross-codec token manipulation (tokens from different codecs are incompatible)

---

## 3. Codec-Based Generation Models: Adaptation for Refinement

### 3.1 MusicGen (Meta, 2023)

- **Architecture:** Single-stage autoregressive Transformer over EnCodec tokens (4 codebooks, 50 Hz, 32kHz)
- **Conditioning:** Text (T5 embeddings), melody (chromagram)
- **Generation:** Delay pattern to efficiently model multiple codebooks
- **Refinement potential:** Could be fine-tuned for conditional regeneration of specific codebook layers or time segments. The delay pattern architecture naturally supports partial generation.
- **Enhanced decoder:** Multi-Band Diffusion decoder reduces artifacts in generated audio
- **Repo:** [github.com/facebookresearch/audiocraft](https://github.com/facebookresearch/audiocraft)
- **Paper:** Copet et al., "Simple and Controllable Music Generation" (2023)

### 3.2 Stable Audio 2.0 (Stability AI, 2024)

- **Architecture:** Diffusion Transformer (DiT) in continuous latent space, NOT discrete tokens
- **Specs:** 44.1kHz stereo, up to 3 minutes
- **Key feature:** Audio-to-audio generation via natural language prompts
- **Refinement potential:** Native support for iterative refinement through noise-and-denoise with text guidance. Can transform uploaded audio samples.
- **Open weights:** Planned for late 2025
- **Paper:** Evans et al., "Stable Audio Open" [arXiv:2407.14358](https://arxiv.org/abs/2407.14358)

### 3.3 AudioLDM2 (2023-2024)

- **Architecture:** Latent diffusion with CLAP + Flan-T5 text encoders, GPT-2 projection model
- **Tasks:** Text-to-audio, text-to-music, text-to-speech
- **Refinement potential:** Supports inpainting in latent space; could be adapted for music refinement by conditioning on partial audio
- **Repo:** [github.com/haoheliu/AudioLDM2](https://github.com/haoheliu/AudioLDM2)

### 3.4 UniTok-Audio (October 2025)

- **Architecture:** Decoder-only autoregressive LM (LLaMA-based) over dual-stream codec tokens (H-Codec with acoustic + semantic branches)
- **Tasks:** Speech restoration, voice conversion, separation, target speaker extraction
- **Refinement potential:** Already designed for audio-conditioned generation (restoration, enhancement). The framework naturally extends to music refinement tasks.
- **Paper:** [arXiv:2510.26372](https://arxiv.org/abs/2510.26372)

### 3.5 MIDI-VALLE (ISMIR 2025)

- **Architecture:** VALLE-style codec LM adapted for MIDI-to-audio synthesis
- **Key innovation:** Piano-Encodec (piano-specific audio tokenizer) + discrete MIDI tokenization; conditions on reference audio + MIDI simultaneously
- **Results:** 75% lower FAD than baselines on ATEPP and Maestro
- **Refinement potential:** **Directly relevant to MIDIForge.** Demonstrates that MIDI structure + audio codec tokens can be jointly modeled. Could be adapted for refinement by conditioning on both existing audio tokens and modified MIDI.
- **Repo:** [github.com/nii-yamagishilab/MIDI-VALLE](https://github.com/nii-yamagishilab/MIDI-VALLE)
- **Paper:** Tang et al., [arXiv:2507.08530](https://arxiv.org/abs/2507.08530)

---

## 4. Semantic vs. Acoustic Token Separation

### 4.1 The Core Idea

Separate audio into two token streams:
- **Semantic tokens:** Capture "what" (content, pitch, rhythm, linguistic meaning)
- **Acoustic tokens:** Capture "how" (timbre, recording quality, room acoustics, fine dynamics)

This separation enables **content-preserving quality editing**: keep semantic tokens, replace acoustic tokens.

### 4.2 Approaches Compared

| System | Semantic Source | Acoustic Source | Disentanglement Method | Music Support |
|--------|---------------|-----------------|----------------------|---------------|
| **SpeechTokenizer** | HuBERT distillation to RVQ-1 | RVQ 2-8 | Distillation loss | No |
| **Mimi** | Dual-stream (SSL) | Dual-stream (waveform) | Joint training + distillation | No |
| **DualCodec** | SSL encoding stream to RVQ-1 | DAC waveform stream to RVQ-rest | Feature subtraction | No |
| **SemantiCodec** | AudioMAE + k-means | Acoustic encoder | Dual-encoder architecture | **Yes** |
| **XY-Tokenizer** | Whisper-initialized encoder | Trainable acoustic encoder | Multi-task ASR + reconstruction | No |
| **DSA-Tokenizer** | ASR-supervised tokens | Mel-spectrogram tokens | Explicit optimization constraints + flow-matching | No |

### 4.3 Key Insight for MIDIForge

**SemantiCodec is the only system with explicit music support and semantic-acoustic separation.** All others are speech-focused. For a music editing system, we would likely need to:

1. Train a music-specific semantic-acoustic codec (using e.g., music-SSL features from MERT or JukeMIR as semantic targets)
2. Or adapt SemantiCodec's dual-encoder approach with music-specific training data

### 4.4 The "Keep Content, Replace Quality" Pipeline

```
Input audio -> Encode -> [Semantic tokens] + [Acoustic tokens]
                              | (keep)           | (replace/regenerate)
                        [Same content]   + [New acoustic tokens]
                              |                    |
                          Decode -> Enhanced/modified audio
```

**Evidence this works:** DualCodec's subtraction method shows clean separation. DSA-Tokenizer demonstrates "flexible recombination" without leakage between semantic and acoustic streams. Voice conversion systems (UniTok-Audio) already do this for speech.

**Challenge for music:** Musical "semantics" are less well-defined than speech phonetics. What is the "content" of a chord? The harmony? The voicing? The exact frequencies? This ambiguity makes music harder than speech for this paradigm.

---

## 5. Hybrid Approaches: MIDI for Structure + Codec for Timbre

### 5.1 MIDI-VALLE: The Existence Proof

MIDI-VALLE directly demonstrates the hybrid approach:
- MIDI provides structure (notes, timing, dynamics)
- Codec tokens provide timbre (via reference audio conditioning)
- Cross-attention between MIDI tokens and audio codec tokens
- Result: high-fidelity piano synthesis from symbolic + audio input

**Architecture details:**
- Piano-Encodec: domain-specific audio tokenizer for piano
- Discrete MIDI tokenization pipeline
- VALLE-style AR model with cross-attention conditioning on both MIDI and audio reference
- 385M parameters for coarse structure, specialized upsampler for fine detail

### 5.2 NCLMCTT: Neural Codec LM for Timbre Transfer

- **Task:** Given MIDI + reference audio -> synthesize in the timbre of the reference
- **Architecture:** 385M transformer for coarse tokens + upsampler for fine acoustic detail
- **Cross-attention:** Explicit timbre conditioning mechanism (11.9% improvement over concatenation)
- **Flexible reference:** 1-5 second audio references for timbre specification
- **Paper:** [OpenReview](https://openreview.net/forum?id=VXJmvY9Lvb)

### 5.3 MIDI-AudioLDM

- MIDI-conditional text-to-audio synthesis using latent diffusion
- MIDI provides fine-grained temporal structure
- Text provides semantic/stylistic guidance

### 5.4 Proposed Hybrid Architecture for MIDIForge

```
                    +-------------------+
                    |  MIDI Encoder     | (Note events, timing, dynamics)
                    |  (Transformer)    |
                    +---------+---------+
                              | cross-attention
+----------------+    +-------v--------+    +----------------+
| Input Audio    |--->|  Fusion Model  |--->| Output Codec   |
| Codec Tokens   |    |  (Transformer) |    |   Tokens       |
+----------------+    +-------+--------+    +----------------+
                              | cross-attention
                    +---------v---------+
                    | Timbre/Style      | (Reference audio codec tokens)
                    | Conditioning      |
                    +-------------------+
```

**Key design decisions:**
- MIDI provides note-level editability (add/remove/modify notes)
- Codec tokens preserve the actual sonic quality of the recording
- Cross-attention allows the model to align MIDI events with codec token positions
- Timbre conditioning allows style transfer without losing structure

---

## 6. Radical Ideas

### 6a. Audio Photoshop: Diffusion Inpainting on Codec Tokens

**Concept:** Treat the 2D token grid (time x RVQ layers) as an "image" and apply inpainting techniques.

**How it works:**
1. User selects a region in the token grid (e.g., bars 4-8, all RVQ layers)
2. Mask those tokens
3. Run discrete diffusion conditioned on surrounding context + text/MIDI guidance
4. Infilled tokens seamlessly blend with existing audio

**Evidence:** Token-Based Audio Inpainting via Discrete Diffusion ([arXiv:2507.08333](https://arxiv.org/abs/2507.08333)) already demonstrates this for single-codebook (WavTokenizer) tokens. Extension to multi-codebook RVQ grids is the next step.

**Extensions:**
- "Content-aware fill": Replace only specific instrument tracks in a mix
- "Clone stamp": Copy timbral characteristics from one section to another
- "Layer editing": Modify only upper RVQ layers (timbre) while preserving lower layers (structure)

**Feasibility: HIGH** - Core technology exists, needs music-specific training.

### 6b. Codec-to-Codec Translation (Low-Quality to High-Quality Tokens)

**Concept:** Train a token-to-token translation model that maps low-bitrate codec tokens to high-bitrate codec tokens, effectively "upscaling" compressed audio in token space.

**How it works:**
1. Encode audio with low-bitrate codec (e.g., SemantiCodec at 0.31 kbps, 25 tokens/s)
2. Translation model predicts corresponding high-bitrate tokens (e.g., DAC at 8 kbps, 900 tokens/s)
3. Decode high-bitrate tokens for high-fidelity output

**Evidence:**
- CodecFlow performs bandwidth extension in codec latent space ([Interspeech 2025](https://www.isca-archive.org/interspeech_2025/liu25p_interspeech.pdf))
- Audio Super-Resolution with Latent Bridge Models maps low-res to high-res in latent space ([arXiv:2509.17609](https://arxiv.org/abs/2509.17609))
- AudioSR achieves versatile audio super-resolution at scale

**Variant: Cross-codec translation.** Map WavTokenizer tokens (40/s, single codebook, semantic-rich) to EnCodec tokens (50 Hz, 4 codebooks, acoustic-rich). The semantic codec provides editability; the acoustic codec provides fidelity.

**Feasibility: MEDIUM** - Requires training paired data (same audio encoded with both codecs), but this is trivially obtainable.

### 6c. Multi-Resolution Editing

**Concept:** Edit at multiple temporal and spectral resolutions simultaneously using a hierarchy of codecs.

**Architecture:**
```
Level 1: SemantiCodec (25 tok/s)  -> Song structure, harmonic progression
Level 2: WavTokenizer (75 tok/s)  -> Melodic contour, rhythmic patterns
Level 3: EnCodec (200 tok/s @4cb) -> Timbral detail, dynamics, articulation
Level 4: DAC (900 tok/s @9cb)     -> Full acoustic fidelity
```

**Editing workflow:**
1. User edits at the most appropriate resolution for their intent
2. Changes cascade downward: structural edits at Level 1 trigger regeneration of Levels 2-4
3. Timbral edits at Level 3 only regenerate Level 4
4. A trained "cascade model" handles inter-level consistency

**Evidence:** Multi-Scale RVQ (MSRVQ) already applies quantizers at different temporal resolutions within a single codec. This extends the principle across codec families.

**Feasibility: LOW-MEDIUM** - Highly novel; requires significant research into cross-resolution consistency.

### 6d. Codec Latent Space as RL State Space

**Concept:** Frame audio refinement as a reinforcement learning problem where the agent operates on codec tokens.

**Formulation:**
- **State:** Current sequence of codec tokens
- **Action:** Token-level operations (replace token i with token j, insert, delete)
- **Reward:** Composite of perceptual quality (UTMOS/VISQOL), fidelity to reference (SI-SNR), and aesthetic rating (Audiobox Aesthetics)
- **Policy:** Transformer trained with PPO/DPO on token-editing trajectories

**Evidence:**
- **MusicRL** ([arXiv:2402.04229](https://arxiv.org/abs/2402.04229)): RLHF for music generation with 300K pairwise preferences
- **SMART** (April 2025): RL with Audiobox Aesthetics rewards for piano MIDI refinement; demonstrated improved subjective ratings but reduced diversity with over-optimization ([arXiv:2504.16839](https://arxiv.org/abs/2504.16839))
- **NotaGen CLaMP-DPO** (IJCAI 2025): DPO for symbolic music generation
- **Fine-tuning TTS with RL** (Interspeech 2025): RL for diffusion-based TTS quality improvement

**MIDIForge application:** Train an RL agent that iteratively edits codec tokens to maximize a reward combining "similarity to original" + "improvement in target metric" (e.g., clarity, instrument balance, dynamic range).

**Feasibility: MEDIUM** - RL infrastructure exists; main challenge is designing reward functions that capture musical quality without mode collapse.

### 6e. Audio Upscaling in Token Space

**Concept:** Predict missing RVQ layers to enhance audio quality without re-encoding.

**How it works:**
1. Start with coarse tokens (RVQ layers 1-2 only)
2. An upsampler model predicts layers 3-8 conditioned on the coarse tokens + optional text/MIDI guidance
3. Result: high-fidelity audio from minimal token representation

**Evidence:**
- MIDI-VALLE and NCLMCTT both use a coarse-to-fine architecture: AR model for coarse tokens + specialized upsampler for fine tokens
- MaskGCT's two-stage (semantic to acoustic) is conceptually similar
- Compressed-to-fine language modeling explicitly compresses long-range tokens while retaining local detail

**Extensions:**
- **Guided upscaling:** User specifies "make the guitar brighter" -> upper RVQ layers are predicted with timbral guidance
- **Style-transfer upscaling:** Predict upper layers conditioned on a reference recording's upper layers
- **Iterative upscaling:** Progressive refinement, one RVQ layer at a time, with user feedback at each stage

**Feasibility: HIGH** - Coarse-to-fine prediction is well-established; main work is music-domain training.

### 6f. BONUS: Codec Token Interpolation for Smooth Transitions

**Concept:** Interpolate between two sets of codec tokens in the quantized latent space to create smooth transitions, crossfades, or morphs.

- Interpolate VQ indices by moving through codebook embedding space
- Enable "audio morphing" between two recordings
- Create smooth transitions that are impossible with simple crossfades

### 6g. BONUS: Adversarial Token Refinement

**Concept:** Train a discriminator on "real" codec tokens (from high-quality recordings) vs. "fake" tokens (from generation/editing). Use the discriminator's gradients to iteratively refine tokens toward higher quality.

- Similar to GAN-based image refinement but in discrete token space
- Could use straight-through estimator or Gumbel-softmax for gradient flow through discrete tokens

---

## 7. Honest Weaknesses: Why This Might Be WORSE Than MIDI

### 7.1 Token Sequence Length is a Fundamental Problem

| Codec | Tokens/second | 30s audio | 3min audio |
|-------|--------------|-----------|------------|
| SemantiCodec (25 tok/s) | 25 | 750 | 4,500 |
| WavTokenizer (40 tok/s) | 40 | 1,200 | 7,200 |
| WavTokenizer (75 tok/s) | 75 | 2,250 | 13,500 |
| EnCodec (4cb x 50Hz) | 200 | 6,000 | 36,000 |
| DAC (9cb x 86Hz) | ~774 | 23,220 | 139,320 |

**Context window problem:** A 2048-token context window covers only 27 seconds with WavTokenizer (75 tok/s) but only 2.6 seconds with DAC. For full songs (3-5 minutes), even the most compressed codecs require 7K-20K tokens, demanding very large context windows or specialized architectures.

**Compare to MIDI:** A full piano piece might be only 500-2000 MIDI events. MIDI is 10-100x more compact for the same musical content.

### 7.2 Editing Artifacts and Boundary Problems

- **Discontinuities:** Replacing a segment of tokens creates boundary artifacts where the replaced region meets the original. Unlike MIDI (which is purely symbolic), codec tokens encode overlapping temporal context, so hard boundaries in token space create audible glitches.
- **No ground truth for edits:** When you edit MIDI, the result is deterministic (change note 60 to 62 = pitch up a whole step). When you edit codec tokens, the result depends on the decoder's interpretation of the new token sequence, which may not match expectations.
- **One-to-many mapping:** Multiple valid token sequences can produce perceptually similar audio, but a model trained on one may not generalize to edited versions.

### 7.3 Information Loss and Reconstruction Ceiling

- Even the best codecs introduce artifacts, especially for complex polyphonic music
- Encoding -> editing -> decoding accumulates errors (similar to repeatedly JPEG-compressing an image)
- Multi-pass editing (encode -> edit -> decode -> re-encode -> edit -> decode) degrades quality exponentially
- **Compare to MIDI:** MIDI is lossless for structural information. You can edit a MIDI file 1000 times with zero degradation.

### 7.4 Lack of Symbolic Interpretability

- Codec tokens are opaque: token 4827 at position 150 has no human-interpretable meaning
- MIDI events are fully interpretable: Note On, channel 1, pitch 60, velocity 100
- This makes codec editing fundamentally harder to debug, visualize, and explain to users
- Building a UI for codec token editing requires learned visualizations/proxies

### 7.5 Training Data and Domain Specificity

- Most advanced codecs (Mimi, DualCodec, SpeechTokenizer, XY-Tokenizer, DSA-Tokenizer) are **speech-only**
- Music-capable codecs (EnCodec, DAC, WavTokenizer, SemantiCodec) have weaker semantic-acoustic disentanglement
- A music-specific DualCodec-style system would need to be trained from scratch
- Music SSL models (MERT, JukeMIR) exist but are less mature than speech SSL (HuBERT, WavLM)

### 7.6 Latency and Computational Cost

- Encoding + decoding through a neural codec adds significant latency (100ms-1s depending on model)
- Diffusion-based decoders (SemantiCodec) are even slower
- Interactive editing requires near-real-time feedback, which codec approaches struggle with
- **Compare to MIDI:** MIDI rendering is effectively instant with modern synthesizers

### 7.7 The Fundamental Tension

**MIDI excels at:** Structure, editability, compactness, interpretability, losslessness

**Codec tokens excel at:** Preserving actual recorded sound, timbre, performance nuance, room acoustics

**The uncomfortable truth:** For the specific task of "refining music," MIDI may actually be superior for structural edits (wrong notes, timing, arrangement), while codec tokens may only be superior for "sonic" edits (EQ, timbre, spatial qualities). A hybrid approach is likely optimal.

---

## 8. Recommendations for MIDIForge

### 8.1 Most Promising Direction: Hybrid MIDI + Codec

Based on this research, the strongest approach combines both:

1. **Use MIDI for structural editing** (notes, timing, arrangement)
2. **Use codec tokens for sonic editing** (timbre, quality, expression)
3. **MIDI-VALLE-style cross-attention** to bridge the two representations
4. **WavTokenizer** as the codec backbone (best compression-to-quality ratio, single codebook simplifies editing)

### 8.2 Immediate Experiments to Run

1. **Train a music-specific WavTokenizer** and evaluate token-level editability
2. **Replicate token-based inpainting** (arXiv:2507.08333) on diverse music data
3. **Build a MIDI-conditioned codec token predictor** inspired by MIDI-VALLE
4. **Evaluate codec-to-codec translation** with paired encodings

### 8.3 Key Papers to Read in Full

1. Token-Based Audio Inpainting via Discrete Diffusion - [arXiv:2507.08333](https://arxiv.org/abs/2507.08333)
2. MIDI-VALLE - [arXiv:2507.08530](https://arxiv.org/abs/2507.08530)
3. WavTokenizer - [ICLR 2025](https://openreview.net/forum?id=yBlVlS2Fd9)
4. DualCodec - [arXiv:2505.13000](https://arxiv.org/abs/2505.13000)
5. MaskGCT - [arXiv:2409.00750](https://arxiv.org/abs/2409.00750)
6. SemantiCodec - [arXiv:2405.00233](https://arxiv.org/abs/2405.00233)
7. MusicRL - [arXiv:2402.04229](https://arxiv.org/abs/2402.04229)
8. AUDIT - [arXiv:2304.00830](https://arxiv.org/abs/2304.00830)
9. DSA-Tokenizer - [arXiv:2601.09239](https://arxiv.org/abs/2601.09239)
10. SMART - [arXiv:2504.16839](https://arxiv.org/abs/2504.16839)

---

## Sources

- [AudioCodecBench](https://arxiv.org/html/2509.02349v1) - Comprehensive benchmark for audio codec evaluation
- [Discrete Audio Tokens: More Than a Survey](https://arxiv.org/html/2506.10274v3) - Survey of discrete audio tokenization
- [EnCodec GitHub](https://github.com/facebookresearch/encodec) - Meta's neural audio codec
- [DualCodec](https://arxiv.org/html/2505.13000v1) - Semantically-enhanced neural audio codec
- [Kyutai Codec Explainer](https://kyutai.org/codec-explainer) - Neural audio codecs overview
- [WavTokenizer Paper](https://arxiv.org/html/2408.16532v1) - Single-codebook audio tokenizer
- [WavTokenizer GitHub](https://github.com/jishengpeng/WavTokenizer) - ICLR 2025 SOTA codec
- [SemantiCodec](https://arxiv.org/abs/2405.00233) - Ultra low bitrate semantic audio codec
- [SemantiCodec Demo](https://haoheliu.github.io/SemantiCodec/) - Demo and samples
- [Mimi on HuggingFace](https://huggingface.co/kyutai/mimi) - Kyutai's streaming codec
- [Moshi GitHub](https://github.com/kyutai-labs/moshi) - Speech-text foundation model using Mimi
- [MusicGen / Audiocraft](https://github.com/facebookresearch/audiocraft) - Meta's music generation framework
- [Stable Audio 2.0](https://stability.ai/news/stable-audio-2-0) - Stability AI's diffusion music generator
- [Stable Audio Open](https://arxiv.org/html/2407.14358v2) - Open-weight audio generation
- [AudioLDM2](https://github.com/haoheliu/AudioLDM2) - Text-to-audio latent diffusion
- [MIDI-VALLE](https://arxiv.org/abs/2507.08530) - Piano synthesis via neural codec LM
- [MIDI-VALLE GitHub](https://github.com/nii-yamagishilab/MIDI-VALLE) - Code and models
- [NCLMCTT](https://openreview.net/forum?id=VXJmvY9Lvb) - Timbre transfer via codec LM
- [MaskGCT](https://arxiv.org/abs/2409.00750) - Masked generative codec transformer (ICLR 2025)
- [Amphion / MaskGCT Code](https://github.com/open-mmlab/Amphion) - Open-source audio toolkit
- [AUDIT](https://arxiv.org/abs/2304.00830) - Instruction-guided audio editing (NeurIPS 2023)
- [AUDIT Demo](https://audit-demo.github.io/) - Audio editing demos
- [Token-Based Audio Inpainting](https://arxiv.org/abs/2507.08333) - Discrete diffusion for music inpainting
- [UniTok-Audio](https://arxiv.org/abs/2510.26372) - Unified audio generation framework
- [XY-Tokenizer](https://arxiv.org/abs/2506.23325) - Semantic-acoustic conflict mitigation
- [DSA-Tokenizer](https://arxiv.org/abs/2601.09239) - Disentangled semantic-acoustic tokenization
- [SAC](https://arxiv.org/abs/2510.16841) - Semantic-Acoustic dual-stream codec
- [UniCodec](https://aclanthology.org/2025.acl-long.937.pdf) - Unified audio codec (ACL 2025)
- [MusicRL](https://arxiv.org/abs/2402.04229) - Aligning music generation to human preferences
- [SMART](https://arxiv.org/abs/2504.16839) - RL tuning for symbolic music with audio rewards
- [AudioSR](https://audioldm.github.io/audiosr/) - Versatile audio super-resolution
- [Audio Super-Resolution Latent Bridge](https://arxiv.org/abs/2509.17609) - Bridge models for upscaling
- [CodecFlow BWE](https://www.isca-archive.org/interspeech_2025/liu25p_interspeech.pdf) - Codec-based bandwidth extension
- [Codec BPE](https://github.com/AbrahamSanders/codec-bpe) - BPE for RVQ-based codecs
- [Codec Does Matter](https://arxiv.org/html/2408.17175v1) - Semantic shortcomings of codecs for audio LMs
- [DualCodec Demo](https://dualcodec.github.io/) - Demo page
