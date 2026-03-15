# Agent 4: Codec Explorer — MIDIForge Research Report v1

**Hypothesis**: Instead of MIDI (which loses timbre and expression), edit learned discrete audio tokens directly for music refinement.

---

## 1. Codecs SOTA (2025-2026): Reconstruction Quality Ceiling for Music

### Codec Landscape Overview

The neural audio codec space has exploded in 2025-2026, with a clear trend toward disentangled representations, lower frame rates, and domain-adaptive architectures. Here is the current state of play:

#### EnCodec (Meta, 2022-2023)
- **Architecture**: CNN encoder-decoder with RVQ bottleneck, 4-8 codebooks at 50 Hz
- **Strengths**: Best overall reconstruction fidelity across SDR, SI-SNR, VISQOL, and SingMOS at higher bitrates. Strong music performance. Mature ecosystem (AudioCraft).
- **Weaknesses**: High token count per second (4 codebooks x 50 Hz = 200 tokens/s). Not semantically enriched.
- **Repo**: [github.com/facebookresearch/encodec](https://github.com/facebookresearch/encodec)
- **Paper**: [High Fidelity Neural Audio Compression (2022)](https://arxiv.org/abs/2210.13438)

#### DAC (Descript Audio Codec, 2023)
- **Architecture**: RVQ-based, 9 codebooks, 44.1 kHz support
- **Strengths**: Strong perceptual scores (VISQOL, SingMOS). Excellent for music — trained on diverse audio. Perceptually plausible reconstructions.
- **Weaknesses**: Surprisingly poor time-domain metrics (negative SI-SNR). Relies heavily on adversarial/perceptual optimization, not time-domain fidelity. This is fine for listening but problematic for precise editing.
- **Repo**: [github.com/descriptinc/descript-audio-codec](https://github.com/descriptinc/descript-audio-codec)
- **Paper**: [High-Fidelity Audio Compression with Improved RVQGAN (2023)](https://arxiv.org/abs/2306.06546)

#### WavTokenizer (ICLR 2025)
- **Architecture**: Single quantizer, 40 or 75 tokens per second at 24 kHz. Extreme compression.
- **Strengths**: At 0.9 kbps, outperforms DAC at 9 kbps on speech. UTMOS scores are state-of-the-art. Expanding codebook from 1024 to 4096 gives significant quality gains (+0.55 UTMOS, +0.6 PESQ, +0.5 STOI).
- **Critical weakness for music**: Performance **decreases significantly on music datasets**. Small codebook size and single-codebook strategy limit token combinations needed for acoustic detail in music. AudioCodecBench confirms poor music modeling.
- **Repo**: [github.com/jishengpeng/WavTokenizer](https://github.com/jishengpeng/WavTokenizer)
- **Paper**: [WavTokenizer (ICLR 2025)](https://arxiv.org/abs/2408.16532)

#### Mimi (Kyutai, 2024)
- **Architecture**: Streaming codec with semantic distillation, used in Moshi dialogue system
- **Strengths**: Low latency, good semantic content. Optimized for real-time speech.
- **Weaknesses**: Not trained on music datasets — not evaluated for music reconstruction.
- **Reference**: [Kyutai codec explainer](https://kyutai.org/codec-explainer)

#### SpeechTokenizer (2023)
- **Architecture**: RVQ with semantic distillation — RVQ-1 captures semantic content via SSL distillation loss, remaining layers capture acoustic detail.
- **Strengths**: Clean separation of semantic (RVQ-1) vs acoustic (RVQ 2+). Influential architecture design.
- **Weaknesses**: Speech-focused; not designed for music.
- **Paper**: [SpeechTokenizer (2023)](https://arxiv.org/abs/2308.16692)

#### SemantiCodec (2024)
- **Architecture**: Dual-encoder (AudioMAE semantic + acoustic encoder). Ultra-low bitrate (0.31-1.40 kbps).
- **Strengths**: Works across general sound (speech, music, environmental). Semantic encoder provides rich representations.
- **Weaknesses**: Incomplete semantic-acoustic disentanglement. Performance decreases significantly on music datasets — same small-codebook limitation as WavTokenizer.
- **Page**: [SemantiCodec demo](https://haoheliu.github.io/SemantiCodec/)

#### UniCodec (ACL 2025)
- **Architecture**: Single domain-adaptive codebook with Mixture-of-Experts strategy + self-supervised mask prediction.
- **Strengths**: First unified codec excelling across speech, music, AND sound with a single codebook. Outperforms domain-specific codecs on both acoustic and semantic representations. MoE codebook adapts to each domain.
- **Key innovation**: Domain-adaptive partitioned codebook captures distinct characteristics per domain without separate models.
- **Repo**: [github.com/Jiang-Yidi/UniCodec](https://github.com/Jiang-Yidi/UniCodec)
- **Paper**: [UniCodec (ACL 2025)](https://aclanthology.org/2025.acl-long.937/)

#### Stable Codec (Stability AI, 2025)
- **Architecture**: Large transformer with Finite Scalar Quantization (FSQ), sliding window attention.
- **Strengths**: SOTA speech quality at 400-700 bps. Massive parameter scaling improves quality.
- **Weaknesses**: Hard requirement for FlashAttention (no CPU inference). Speech-focused. Not validated on music.
- **Repo**: [github.com/Stability-AI/stable-codec](https://github.com/Stability-AI/stable-codec)
- **Paper**: [Scaling Transformers for Low-Bitrate High-Quality Speech Coding](https://arxiv.org/abs/2411.19842)

#### X-Codec / XCodec2.0 (AAAI 2025)
- **Architecture**: "X-shaped" structure integrating semantic features (HuBERT) before RVQ + semantic reconstruction loss after RVQ.
- **Strengths**: Significantly reduces WER in synthesis. Works across speech, music, and sound generation. Used as baseline codec in XCodec2.0 for joint semantic-acoustic modeling.
- **Repo**: [github.com/zhenye234/xcodec](https://github.com/zhenye234/xcodec)
- **Paper**: [Codec Does Matter (AAAI 2025)](https://arxiv.org/abs/2408.17175)

#### SNAC (Multi-Scale Neural Audio Codec, 2024)
- **Architecture**: Multi-Scale RVQ where quantizers operate at different temporal resolutions.
- **Strengths**: Efficiently captures both coarse (low frame rate) and fine (high frame rate) audio structure. More efficient compression through hierarchical temporal resolution.
- **Paper**: [SNAC](https://arxiv.org/abs/2410.14411)

### Music Reconstruction Quality Ceiling

**The honest answer**: For music specifically, the quality ceiling is lower than for speech. Key findings from AudioCodecBench (2025):

| Codec | Best Domain | Music Quality | Tokens/sec |
|-------|------------|---------------|------------|
| EnCodec (high bitrate) | General | Good | ~200 |
| DAC | Music/General | Good (perceptual) | ~450 |
| WavTokenizer | Speech | **Poor for music** | 40-75 |
| UniCodec | All domains | Competitive | Single codebook |
| SemantiCodec | General sound | Degrades on music | Very low |

**Bottom line**: Multi-codebook systems (EnCodec, DAC) remain best for music reconstruction. Single-codebook extreme compression (WavTokenizer, SemantiCodec) sacrifices music quality. UniCodec's domain-adaptive MoE approach is the most promising direction for music-capable unified codecs.

---

## 2. Audio Token Editing: Can We Edit Tokens Meaningfully?

### RVQ Layer Semantics: Structure vs Detail

The hierarchical nature of RVQ creates a natural editing interface:

- **Lower RVQ layers (1-2)**: Encode coarse structure — pitch contour, phonemic/harmonic content, temporal structure. In SpeechTokenizer, RVQ-1 is explicitly trained to align with semantic (SSL) features. Editing these layers changes **what** is being played.
- **Upper RVQ layers (3+)**: Encode fine acoustic detail — timbre nuances, noise characteristics, micro-timing, room acoustics. Editing these changes **how** it sounds without altering content.

### Key Research on Token-Level Editing

#### RVQ Dropout / Selective Layer Usage
During training, systems like MaskGCT (ICLR 2025) employ RVQ dropout — randomly using only the first q quantizers (q sampled from [0, N-1]). This demonstrates that audio can be reconstructed from partial RVQ layers, enabling:
- **Layer surgery**: Replace upper layers to change timbre while preserving melody
- **Progressive refinement**: Generate coarse tokens first, then add detail layers
- **Quality scaling**: Use fewer layers for faster preview, all layers for final render

#### Factorized RVQ-GAN / HAC (Interspeech 2025)
- Proposes Hierarchical Audio Codec (HAC) that factorizes the bottleneck into three linguistic levels: acoustic, phonetic, and lexical
- Uses HuBERT distillation for phoneme structure + LaBSE distillation for lexical cues
- Result: Disentangled token sets where one aligns with phonemes and another captures word-level semantics
- **Implications for editing**: True disentanglement means you can surgically replace content tokens without affecting style tokens
- **Paper**: [Factorized RVQ-GAN (Interspeech 2025)](https://arxiv.org/abs/2506.15456)

#### Token-Based Audio Inpainting via Discrete Diffusion (July 2025)
- **First approach applying discrete diffusion over tokenized music representations**
- Uses WavTokenizer to compress audio into discrete tokens, then formulates inpainting as discrete sequence completion
- Incorporates derivative-based regularization for smooth temporal dynamics + span-based absorbing transitions
- Tested on MusicNet and MAESTRO with gaps up to 750ms — outperforms baselines for gaps >= 150ms
- **This is the closest existing work to "Audio Photoshop" on codec tokens**
- **Paper**: [Token-Based Audio Inpainting via Discrete Diffusion](https://arxiv.org/abs/2507.08333)

#### Codec BPE (2024-2025)
- Flattens multi-level RVQ codes and applies BPE tokenization
- Achieves 2-5x sequence length reduction compared to directly modeling flattened codebooks
- Enables more efficient editing by operating on higher-level token units
- **Repo**: [github.com/AbrahamSanders/codec-bpe](https://github.com/AbrahamSanders/codec-bpe)

### Can We Edit Tokens Meaningfully?

**Yes, with caveats**:
1. **Layer replacement works**: Swapping upper RVQ layers (timbre/detail) while keeping lower layers (structure) is well-supported by the architecture
2. **Inpainting works**: Discrete diffusion on codec tokens can fill gaps coherently (proven on music)
3. **The hard part**: Precisely targeting a specific instrument or musical element within a mixed token representation. Tokens encode the full mixture, not individual sources.

---

## 3. Codec-Based Generation: MusicGen, Stable Audio, AudioLDM2 — Adaptation for Refinement

### MusicGen (Meta)
- **Architecture**: Single-stage autoregressive transformer over 32 kHz EnCodec tokens (4 codebooks at 50 Hz)
- **Training**: ~400K recordings, 20K hours of licensed music
- **Conditioning**: Text descriptions, audio prompts, melodic conditioning
- **Quality enhancement**: Multi-Band Diffusion (MBD) decoder generates samples with fewer artifacts
- **Adaptation for refinement**: Could use prefix/continuation mechanism — encode existing audio as tokens, then continue/modify. Melodic conditioning enables structural guidance.
- **Repo**: [github.com/facebookresearch/audiocraft](https://github.com/facebookresearch/audiocraft)
- **Paper**: [Simple and Controllable Music Generation (2023)](https://arxiv.org/abs/2306.05284)

### Stable Audio / Stable Audio Open (Stability AI, 2024)
- **Architecture**: Latent diffusion model (DiT) operating on a VAE latent space at 21.5 Hz. Variable-length stereo at 44.1 kHz, up to 47 seconds.
- **Key advantage for refinement**: Operates in continuous latent space, not discrete tokens. This means:
  - Diffusion-based editing (SDEdit, inpainting) can work naturally
  - Gradual denoising enables partial refinement (add small noise, re-denoise)
  - T5 text conditioning for semantic control
- **Limitation**: CC-licensed training data limits stylistic range
- **Repo**: [stabilityai/stable-audio-open-1.0](https://huggingface.co/stabilityai/stable-audio-open-1.0)
- **Paper**: [Stable Audio Open (2024)](https://arxiv.org/abs/2407.14358)

### AudioLDM2 (2023)
- **Architecture**: Latent diffusion conditioned on "Language of Audio" (LOA) — AudioMAE + GPT-2 + CLAP/Flan-T5
- **Capabilities**: Text-to-audio, audio-to-audio style transfer, cross-modal generation
- **Adaptation for refinement**: The audio-to-audio pipeline is directly usable — encode input, add controlled noise, re-denoise with text guidance. This is essentially the SDEdit paradigm.
- **Repo**: [github.com/haoheliu/AudioLDM2](https://github.com/haoheliu/AudioLDM2)

### AUDIT: Instruction-Guided Audio Editing (2023)
- **Architecture**: Latent diffusion model trained on (instruction, input, output) triplets
- **Capabilities**: Adding, dropping, replacing, inpainting, super-resolution of audio segments
- **Key insight**: Learns to modify only segments that need editing by comparing input/output differences
- **Best inpainting performance**: LSD 1.32, KL 0.75, FD 18.17
- **Paper**: [AUDIT (2023)](https://arxiv.org/abs/2304.00830)

### Arrange, Inpaint, and Refine (IJCAI 2024)
- Enables flexible editing of arbitrary audio segments: re-generating (inpainting), refining based on prescribed content, re-arranging with semantic controls
- Steerable long-term music audio generation and editing
- **Paper**: [Arrange, Inpaint, and Refine (IJCAI 2024)](https://www.ijcai.org/proceedings/2024/0851.pdf)

### Adaptation Strategy for MIDIForge Refinement

The most promising approach combines:
1. **Encode** AI-generated audio into codec tokens (EnCodec or UniCodec for music quality)
2. **Identify** regions needing refinement (via evaluation metrics or human feedback)
3. **Apply** targeted editing: discrete diffusion inpainting for local fixes, layer replacement for timbre adjustment, or SDEdit-style partial re-generation for broader changes
4. **Decode** back to audio

---

## 4. Semantic vs Acoustic: Keep Content, Replace Quality Tokens

### The Disentanglement Landscape (2025-2026)

The field has converged on a clear goal: separate **what is being said/played** (semantic) from **how it sounds** (acoustic/style). This is exactly what MIDIForge needs — keep the musical content but upgrade the sonic quality.

#### DualCodec (Interspeech 2025)
- **Architecture**: Dual-stream tokenization with SSL path (w2v-BERT semantic tokens) and waveform path (acoustic tokens)
- **Frame rates**: 12.5-25 Hz — significantly lower than standard 50 Hz codecs
- **Key innovation**: RVQ-1 and RVQ-rest tokens come from different sources (semantic vs waveform), unlike SpeechTokenizer which distills both from the same stream
- **Result**: Improved intelligibility with reduced sequence length
- **Paper**: [DualCodec (Interspeech 2025)](https://arxiv.org/abs/2505.13000)

#### SAC: Semantic-Acoustic Dual-Stream Codec (October 2025)
- **Architecture**: Dedicated dual-stream with separate semantic and acoustic encoders
- **Key advance over SemantiCodec**: SAC achieves **clean disentanglement** — the semantic stream is minimally influenced by the acoustic stream during decoding. SemantiCodec's separation remains incomplete.
- **Performance**: SOTA reconstruction across bitrates (clean and noisy conditions), high UTMOS + low WER
- **Application**: Single-stage AR TTS that outperforms SOTA AR systems
- **Repo**: [github.com/Soul-AILab/SAC](https://github.com/Soul-AILab/SAC)
- **Paper**: [SAC (2025)](https://arxiv.org/abs/2510.16841)

#### DSA-Tokenizer (January 2026)
- **Architecture**: Constrained dual-stream with ASR-supervised semantic tokens + mel-spectrogram-supervised acoustic tokens + flow-based hierarchical fusion decoder
- **Training**: Joint reconstruction-recombination strategy — self-reconstruction + contextual inpainting enforces robust attribute separation
- **Key innovation**: Flow matching decoder enables cross-utterance recombination without rigid length constraints
- **Result**: Effective disentanglement without leakage; outstanding on acoustic-related LLM tasks
- **Paper**: [DSA-Tokenizer (2026)](https://arxiv.org/abs/2601.09239)

#### XY-Tokenizer (2025)
- Addresses the semantic-acoustic conflict in low-bitrate codecs
- **Paper**: [XY-Tokenizer](https://arxiv.org/abs/2506.23325)

### Application to MIDIForge: The "Keep Content, Replace Quality" Pipeline

```
AI-Generated Music --> Encode with SAC/DualCodec
                        |
              Semantic Stream: musical content (melody, harmony, rhythm)
              Acoustic Stream: sonic quality (timbre, reverb, noise, dynamics)
                        |
              Keep Semantic Tokens --> Replace/Refine Acoustic Tokens
                        |
              Decode --> Higher-quality version of same musical content
```

**This is the most directly applicable codec paradigm for MIDIForge**. If the AI generation gets the notes and rhythm right but sounds artificial, we can theoretically:
1. Extract semantic tokens (preserve the composition)
2. Replace acoustic tokens with those from a high-quality reference (or generate better ones)
3. Decode to get the same music with better sound

**Caveat**: These systems are validated on speech, not music. Music disentanglement is harder because timbre IS content (a violin melody is fundamentally different from a piano melody at the semantic level).

---

## 5. Hybrid: MIDI for Structure + Codec for Timbre

### Cross-Attention Approaches

#### MIDI-VALLE (ISMIR 2025)
- **Architecture**: Neural codec language model conditioned on MIDI input via cross-attention
- **Capability**: Takes target MIDI for synthesis + optional 3-second audio prompt for timbre
- **Result**: Accurate reconstruction across full frequency spectrum, improved timbre realism
- **Key insight**: MIDI provides precise structural control; codec captures acoustic realization
- **Paper**: [MIDI-VALLE (ISMIR 2025)](https://arxiv.org/abs/2507.08530)

#### Controllable Music Loops via Multi-Stage Cross Attention (ACM MM 2024)
- Multi-stage cross attention between MIDI and audio representations
- Instrument-aware reinforcement learning for timbre control
- **Paper**: [Controllable Music Loops (ACM MM 2024)](https://dl.acm.org/doi/10.1145/3664647.3681187)

#### MIDI-AudioLDM
- MIDI-conditional text-to-audio synthesis combining MIDI structure with AudioLDM's generation capabilities
- **Reference**: [MIDI-AudioLDM thesis](https://lauraibnz.github.io/docs/TFM.pdf)

#### VidMuse (CVPR 2025)
- Video-to-music generation with long-short-term modeling
- Uses codec tokens for audio generation conditioned on visual structure
- **Paper**: [VidMuse (CVPR 2025)](https://openaccess.thecvf.com/content/CVPR2025/papers/Tian_VidMuse_A_Simple_Video-to-Music_Generation_Framework_with_Long-Short-Term_Modeling_CVPR_2025_paper.pdf)

### The MIDI + Codec Hybrid for MIDIForge

The ideal architecture:

```
MIDI Score (from AI or human)
    |
Cross-Attention Transformer
    | (conditioned on)
Audio Prompt (timbre reference) --> Codec Encoder --> Timbre Tokens
    |
Codec Token Generator (AR or diffusion)
    |
Codec Decoder --> High-Quality Audio
```

**MIDI-VALLE proves this works for piano**. The challenge is extending to full ensemble/multi-instrument music. Key issues:
- Multi-instrument MIDI requires handling instrument assignment and mixing
- Cross-attention must learn which MIDI tracks map to which acoustic features
- The audio prompt mechanism needs to handle multiple timbres simultaneously

---

## 6. Radical Ideas

### a) Audio Photoshop: Diffusion Inpainting on Codec Tokens

**Already partially proven** by the Token-Based Audio Inpainting via Discrete Diffusion paper (July 2025).

**Full vision**:
- Represent music as a 2D token map: time x RVQ layers (or time x frequency for single-codebook systems like WavTokenizer/UniCodec)
- Allow "painting" operations: select a region (e.g., bars 8-12, upper frequency content), mask it, and in-paint with discrete diffusion conditioned on surrounding context + text prompt
- Use derivative-based regularization for smooth transitions at edit boundaries
- Progressive editing: coarse pass on lower RVQ layers, then detail pass on upper layers

**MIDIForge application**: After initial AI generation, identify weak sections (via automatic evaluation or human feedback), mask those regions in token space, and re-generate them conditioned on: (a) surrounding musical context, (b) text description of desired improvement, (c) reference audio for timbre matching.

**Feasibility**: HIGH — the core technology (discrete diffusion on codec tokens) already exists. Scaling from 750ms gaps to longer musical phrases and adding conditional control is engineering, not fundamental research.

### b) Codec-to-Codec Translation: Low-Quality to High-Quality Tokens

**Concept**: Train a transformer/diffusion model to translate tokens from a low-quality codec space to a high-quality one, or from a low-bitrate encoding to a high-bitrate encoding of the same content.

**Architecture options**:
1. **Token-level seq2seq**: Map EnCodec 1.5kbps tokens to EnCodec 24kbps tokens
2. **Cross-codec**: Map WavTokenizer tokens (compact, semantic-rich) to DAC tokens (perceptually rich)
3. **Conditional generation**: Use low-quality tokens as conditioning for a diffusion model that generates high-quality tokens

**Related work**:
- Audio Super-Resolution with Latent Bridge Models (2025) — bridges between degraded and clean audio in latent space
- Bandwidth expansion via neural codecs (Interspeech 2025) — noise-robust codec-to-codec quality enhancement
- Music2Latent / Music2Latent2 (2024-2025) — consistency autoencoders that compress into ultra-compact continuous latent (~10 Hz, 64 channels, 4096x compression). Could serve as an intermediate "quality bottleneck."

**MIDIForge application**: Generate music quickly at low quality (few RVQ layers or low bitrate), then "upscale" in token space to full quality. This is analogous to image super-resolution but for audio tokens.

### c) Multi-Resolution Editing via SNAC/MSRVQ

**Concept**: Leverage SNAC's multi-scale temporal resolution to enable editing at different granularities.

```
Level 1 (low rate, ~12 Hz): Overall structure, long-term harmony
Level 2 (mid rate, ~25 Hz): Melodic phrases, rhythmic patterns
Level 3 (high rate, ~50 Hz): Fine detail, transients, articulation
```

**Editing paradigm**:
- **Macro editing**: Change Level 1 tokens to restructure the piece (swap sections, change key)
- **Meso editing**: Modify Level 2 tokens to refine melodies and rhythmic feel
- **Micro editing**: Adjust Level 3 tokens for production quality (attack sharpness, reverb, etc.)

**Advantage over flat RVQ**: Each level operates at its natural temporal resolution, so edits at one level don't require recomputing all levels. This enables a natural "zoom in/zoom out" workflow.

**Related**: SD-Codec (2025) assigns different audio domains (speech, music, SFX) to distinct codebooks using parallel RVQ modules — similar concept of domain-specific encoding at different resolutions.

### d) Codec Latent Space as RL State Space

**Concept**: Define the MIDIForge RL refinement loop directly in codec token space.

```
State:  Current sequence of codec tokens [t1, t2, ..., tn]
Action: Token replacement/insertion/deletion at position i, layer j
Reward: Improvement in evaluation metric (FAD, CLAP score, human preference)
Policy: Transformer that proposes token edits given current state + target description
```

**Why this might work**:
- Sparse autoencoder research (October 2025) shows that codec latent spaces have **interpretable features** — pitch is linearly separable (0.75-0.87 accuracy), loudness partially so. This means RL actions have somewhat predictable effects.
- The discrete nature of tokens makes the action space enumerable (unlike continuous waveform editing)
- Token-level edits are fast to evaluate (decode + compute metric) compared to regenerating from scratch

**Why this might fail**:
- Enormous action space (vocabulary_size x sequence_length x num_layers)
- Each token edit may have non-local effects on the decoded audio
- Reward signal may be too sparse or noisy

**Mitigation**: Use the sparse autoencoder interpretability findings to constrain the action space — only propose edits along interpretable dimensions (pitch, loudness, timbre features).

### e) Audio Upscaling in Token Space

**Concept**: Progressive quality enhancement in token space, analogous to image super-resolution.

**Pipeline**:
1. Start with coarse tokens (RVQ layer 1 only, or heavily quantized)
2. Apply a learned "upscaler" that predicts the missing fine-grained tokens
3. Iterate: each pass adds one RVQ layer or refines existing tokens

**Architecture**: Conditional transformer or diffusion model:
- Input: coarse token sequence + optional text/MIDI conditioning
- Output: refined token sequence with additional RVQ layers populated

**Related work**:
- MaskGCT (ICLR 2025) already uses RVQ dropout during training, proving models can reconstruct from partial layers
- The MusicGen codebook delay pattern inherently generates tokens in a coarse-to-fine order
- Music2Latent2 (2025) — autoregressive decoding of summary embeddings is conceptually similar progressive refinement

**MIDIForge application**: Generate music at low token quality (fast, cheap), then apply progressive upscaling passes. Each pass can be guided by different criteria (structural correctness to harmonic quality to timbral richness to production polish). This naturally aligns with a multi-stage RL refinement loop.

### f) BONUS: Codec Latent Arithmetic (Style Transfer via Token Math)

**Concept**: If codec latent spaces are sufficiently structured (which sparse autoencoder research suggests), then arithmetic in token embedding space could enable:

```
output_tokens = content_tokens + (style_reference - style_neutral)
```

This is the audio equivalent of word2vec arithmetic or StyleGAN latent manipulation. The sparse autoencoder findings show pitch, loudness, and (partially) timbre are linearly encoded, suggesting this kind of arithmetic might work for at least some dimensions.

### g) BONUS: Source-Separated Codec Editing

**Concept**: Combine source separation with codec editing:
1. Separate the mix into stems (vocals, drums, bass, other)
2. Encode each stem with a codec independently
3. Edit individual stem tokens (e.g., replace the drum timbre, refine vocal melody)
4. Re-encode and mix in token or waveform space

**Related**: SD-Codec (2025) already assigns different audio domains to distinct codebooks. CodecSep and SUNAC support prompt-driven masking in codec space.

---

## 7. Honest Weaknesses: Why Codec Editing Might Be WORSE Than MIDI

### Token Sequence Length: The Fundamental Bottleneck

| Approach | Tokens for 3-min song | Transformer cost |
|----------|----------------------|-----------------|
| MIDI | ~2,000-5,000 | Trivial |
| WavTokenizer (40 Hz) | 7,200 | Manageable |
| EnCodec (4 codebooks x 50 Hz) | 36,000 | Expensive |
| DAC (9 codebooks x 50 Hz) | 81,000 | Very expensive |

Even WavTokenizer's extreme compression produces 1.4x-3.6x more tokens than MIDI for a 3-minute song. EnCodec produces 7-18x more. **Quadratic attention cost makes long-form music generation/editing in token space enormously expensive.**

Solutions exist (sparse attention, hierarchical models, Mamba/SSM architectures, Codec BPE compression), but none eliminate the fundamental information-theoretic reality: audio has more information than symbolic notation.

### Editing Artifacts at Token Boundaries

- Token-level edits create sharp discontinuities when decoded — tokens are learned holistically and don't compose linearly
- Boundary artifacts require explicit smoothing (the derivative regularization in the inpainting paper addresses this, but adds complexity)
- Replacing tokens in the middle of a sequence can cause cascading inconsistencies in autoregressive models

### Information Loss: The Codec Bottleneck

All codecs lose information. For music:
- **WavTokenizer/SemantiCodec**: Lose significant musical detail (proven in AudioCodecBench)
- **EnCodec**: Adds subtle artifacts at lower bitrates, especially for complex polyphonic textures
- **DAC**: Perceptually good but poor time-domain fidelity — editing in this space means edits don't correspond precisely to waveform changes
- **Any codec**: Each encode-decode cycle adds cumulative degradation. An edit pipeline that encodes, edits, decodes, re-encodes, edits, and decodes will accumulate quality loss rapidly.

### The Mixture Problem

Unlike MIDI (where each note is a separate event), codec tokens encode the full audio mixture. This means:
- **You cannot easily edit one instrument without affecting others** unless you first separate sources (which adds its own artifacts)
- A single token encodes the sum of all concurrent sounds — changing it changes everything at that time
- The disentangled semantic/acoustic split helps for global style changes but NOT for instrument-specific editing

### Lack of Musical Structure Awareness

Codec tokens have no inherent understanding of musical concepts:
- They don't know what a "bar" or "beat" is
- They don't represent chords, keys, or scales
- Editing a token to "change the chord from C to Am" requires knowing which tokens encode the harmonic content — this is opaque in current codec representations
- MIDI explicitly represents all of these musical structures, making rule-based and learned editing far more tractable

### Why MIDI Might Still Be Better for MIDIForge

1. **Precision**: MIDI gives note-level control. Codec tokens give time-frequency blob control.
2. **Interpretability**: MIDI is human-readable. Codec tokens are opaque learned representations.
3. **Efficiency**: MIDI sequences are 7-18x shorter. Training, inference, and editing are all cheaper.
4. **Composability**: MIDI edits compose predictably (change a note = that note changes). Codec token edits have unpredictable cascading effects.
5. **Musical structure**: MIDI preserves musical ontology (notes, chords, instruments, dynamics). Codecs destroy this structure.
6. **Synthesis quality**: Modern VST synthesis from MIDI can produce studio-quality audio. The "MIDI sounds bad" problem is a synthesis problem, not a representation problem.

### When Codecs ARE Better Than MIDI

1. **Timbre**: MIDI + VST can only produce sounds the VST supports. Codec space can represent ANY sound.
2. **Continuous expression**: Vibrato, portamento, breath noise, room acoustics — continuous phenomena that MIDI quantizes poorly.
3. **Mixed content**: Vocals, environmental sounds, effects — anything that isn't "notes" is naturally represented in codec space.
4. **End-to-end**: No synthesis pipeline needed. Edit tokens, decode, done.

---

## Summary: Key Takeaways for MIDIForge

### Most Promising Directions

1. **Semantic/acoustic disentanglement** (SAC, DSA-Tokenizer, DualCodec) for "keep content, fix quality" — the most directly applicable paradigm
2. **Discrete diffusion inpainting** on codec tokens for targeted local edits — already proven on music
3. **MIDI-conditioned codec generation** (MIDI-VALLE) as a hybrid approach — MIDI for structure, codec for timbre
4. **Progressive token upscaling** — generate coarse, refine iteratively, natural fit for RL loop

### Recommended Codec for MIDIForge Experiments

- **UniCodec** (ACL 2025) — best unified codec across music/speech/sound, single codebook
- **EnCodec** — most mature ecosystem, good music quality, MusicGen integration
- **SAC** or **DualCodec** — if pursuing the disentangled editing approach

### The Honest Verdict

Codec-space editing is powerful but expensive and opaque. For MIDIForge, the **hybrid approach** (MIDI for structural refinement + codec for quality/timbre refinement) is likely optimal. Pure codec editing should be reserved for aspects that MIDI cannot capture: timbre quality, continuous expression, and the final "production polish" stage.

---

## References and Links

### Codecs
- [EnCodec](https://github.com/facebookresearch/encodec) | [Paper](https://arxiv.org/abs/2210.13438)
- [DAC](https://github.com/descriptinc/descript-audio-codec) | [Paper](https://arxiv.org/abs/2306.06546)
- [WavTokenizer](https://github.com/jishengpeng/WavTokenizer) | [Paper (ICLR 2025)](https://arxiv.org/abs/2408.16532)
- [UniCodec](https://github.com/Jiang-Yidi/UniCodec) | [Paper (ACL 2025)](https://aclanthology.org/2025.acl-long.937/)
- [Stable Codec](https://github.com/Stability-AI/stable-codec) | [Paper](https://arxiv.org/abs/2411.19842)
- [X-Codec](https://github.com/zhenye234/xcodec) | [Paper (AAAI 2025)](https://arxiv.org/abs/2408.17175)
- [SNAC](https://arxiv.org/abs/2410.14411)
- [SemantiCodec](https://haoheliu.github.io/SemantiCodec/)
- [SpeechTokenizer](https://arxiv.org/abs/2308.16692)
- [Mimi / Kyutai](https://kyutai.org/codec-explainer)
- [LongCat Audio Codec](https://github.com/meituan-longcat/LongCat-Audio-Codec)

### Disentanglement and Dual-Stream
- [SAC](https://github.com/Soul-AILab/SAC) | [Paper](https://arxiv.org/abs/2510.16841)
- [DualCodec (Interspeech 2025)](https://arxiv.org/abs/2505.13000)
- [DSA-Tokenizer (2026)](https://arxiv.org/abs/2601.09239)
- [Factorized RVQ-GAN / HAC (Interspeech 2025)](https://arxiv.org/abs/2506.15456)
- [XY-Tokenizer](https://arxiv.org/abs/2506.23325)

### Generation and Editing
- [MusicGen / AudioCraft](https://github.com/facebookresearch/audiocraft) | [Paper](https://arxiv.org/abs/2306.05284)
- [Stable Audio Open](https://arxiv.org/abs/2407.14358) | [Model](https://huggingface.co/stabilityai/stable-audio-open-1.0)
- [AudioLDM2](https://github.com/haoheliu/AudioLDM2)
- [AUDIT](https://arxiv.org/abs/2304.00830)
- [Arrange, Inpaint, and Refine (IJCAI 2024)](https://www.ijcai.org/proceedings/2024/0851.pdf)
- [Token-Based Audio Inpainting via Discrete Diffusion (2025)](https://arxiv.org/abs/2507.08333)
- [MaskGCT (ICLR 2025)](https://proceedings.iclr.cc/paper_files/paper/2025/file/74a31a3b862eb7f01defbbed8e5f0c69-Paper-Conference.pdf)

### Hybrid MIDI + Codec
- [MIDI-VALLE (ISMIR 2025)](https://arxiv.org/abs/2507.08530)
- [Controllable Music Loops (ACM MM 2024)](https://dl.acm.org/doi/10.1145/3664647.3681187)
- [VidMuse (CVPR 2025)](https://openaccess.thecvf.com/content/CVPR2025/papers/Tian_VidMuse_A_Simple_Video-to-Music_Generation_Framework_with_Long-Short-Term_Modeling_CVPR_2025_paper.pdf)

### Interpretability and Analysis
- [Sparse Autoencoders for Audio Latent Spaces (2025)](https://arxiv.org/abs/2510.23802)
- [AudioCodecBench (2025)](https://arxiv.org/abs/2509.02349)
- [Discrete Audio Tokens: More Than a Survey!](https://arxiv.org/abs/2506.10274)
- [Music2Latent](https://github.com/SonyCSLParis/music2latent) | [Paper](https://arxiv.org/abs/2408.06500)
- [Music2Latent2 (2025)](https://arxiv.org/abs/2501.17578)

### Other
- [Codec BPE](https://github.com/AbrahamSanders/codec-bpe)
- [UniTok-Audio](https://arxiv.org/abs/2510.26372)
