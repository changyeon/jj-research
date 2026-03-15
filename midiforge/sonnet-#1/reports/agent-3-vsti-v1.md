# Agent 3 Report: VSTi Engineering for MIDIForge

**Date:** 2026-03-16
**Scope:** AI-driven instrument selection, VSTi parameter control, MIDI-to-audio rendering

---

## 1. Headless VST Hosting

### 1.1 DawDreamer (Primary Recommendation)

**Repository:** https://github.com/DBraun/DawDreamer
**Docs:** https://dirt.design/DawDreamer/
**License:** GPLv3
**Latest:** v0.8.4

DawDreamer is a Python-based DAW framework built on JUCE and nanobind. It is the most mature and feature-complete headless VST host for Python.

**Key capabilities:**
- VST2/VST3 instrument and effect plugin hosting
- Composable DAG-based audio processor graphs (multi-channel routing)
- Parameter automation at audio-rate and PPQN resolution
- MIDI playback, recording, and file export
- FAUST integration with JIT compilation and hot-reloading
- JAX integration for differentiable audio (critical for our pipeline)
- Cross-platform: macOS (ARM/Intel), Windows, Linux, Google Colab, Docker
- Offline (non-realtime) rendering at maximum CPU speed

**MIDIForge fit:** DawDreamer is our best option. It gives us programmatic VST hosting, MIDI rendering, parameter automation, and JAX interop in a single Python package. The GPLv3 license is acceptable for research.

### 1.2 Pedalboard (Spotify)

**Repository:** https://github.com/spotify/pedalboard
**Docs:** https://spotify.github.io/pedalboard/
**License:** GPLv3
**Latest:** v0.9.22

Spotify's audio processing library, built on JUCE. Originally designed for data augmentation in ML pipelines (powers Spotify's AI DJ).

**Key capabilities:**
- VST3 and Audio Unit plugin loading via `load_plugin()`
- Built-in effects: Chorus, Reverb, Compressor, EQ, Delay, etc.
- Instrument plugin support (generate audio from MIDI)
- Streaming audio I/O for real-time processing
- High-performance C++ backend with Python API
- Good plugin compatibility (most VST3 plugins work)

**Limitations:**
- Less flexible than DawDreamer for complex routing
- Some plugins may crash the Python interpreter without warning
- No DAG-based signal chain composition
- No native differentiable/JAX integration

**MIDIForge fit:** Excellent as a secondary tool for effects processing and plugin validation. Simpler API than DawDreamer for straightforward render tasks.

### 1.3 RenderMan (Legacy)

**Repository:** https://github.com/fedden/RenderMan
**License:** Custom/Research

Original command-line VSTi host with Python bindings via Boost.Python. Predecessor to DawDreamer.

**Key capabilities:**
- Set/get synthesizer parameters, random patch generation
- MFCC, FFT, RMS audio feature extraction
- WAV file output

**Limitations:**
- No longer actively maintained
- VSTi-only (no effects chains)
- Limited to older VST2 format
- Build system is fragile (Boost.Python dependencies)

**MIDIForge fit:** Superseded by DawDreamer. Useful only as historical reference. The associated SpiegeLib library (https://github.com/spiegelib/spiegelib) wraps RenderMan for automatic synthesizer programming research.

### 1.4 JUCE Headless Hosting (Custom C++)

**Framework:** https://github.com/juce-framework/JUCE
**License:** GPLv3 / Commercial dual-license

JUCE is the industry-standard C++ framework for audio applications. Building a custom headless host gives maximum control.

**Key capabilities:**
- Full VST2/VST3/AU/LV2/AAX plugin format support
- Complete audio graph with arbitrary routing
- Direct access to plugin GUI state (for preset loading)
- Maximum rendering performance (native C++)

**Notable implementations:**
- **jucebouncer** (https://github.com/bpartridge/jucebouncer): Headless web service for offline audio rendering via VST plugins with JSON-specified parameters

**Limitations:**
- Requires C++ development (no Python without custom bindings)
- Significant engineering effort vs. DawDreamer
- Some plugins render silence in headless mode (no display context)

**MIDIForge fit:** Only if DawDreamer proves insufficient. The development overhead is substantial.

### 1.5 VST 3.8.0 MIT License (October 2025)

**Announcement:** https://www.steinberg.net/press/2025/vst-3-8/
**SDK:** Available on Steinberg Developer Portal

**This is a game-changer for MIDIForge.** On October 20, 2025, Steinberg released the VST3 SDK under the MIT open-source license.

**Implications:**
- **No more licensing restrictions**: Free use, modification, and distribution in any project
- **No signed agreements**: Previously required Steinberg license agreement
- **Commercial use allowed**: Both open-source and commercial projects
- **MIDI 2.0 support**: New interfaces for MIDI 2.0 in VST 3.8
- **Open-source DAW ecosystem**: Enables new tools to freely implement VST3 hosting
- **JUCE compatibility**: JUCE already supports VST3; MIT license removes the last friction

**For MIDIForge:** We can build and distribute VST3 hosting tools without any licensing concerns. This removes a major historical barrier to programmatic VST usage in research.

---

## 2. Free VSTi for Research

### 2.1 Tier 1: Studio-Quality Synthesizers

#### Vital (Wavetable Synthesizer)
- **Website:** https://vital.audio/
- **License:** GPLv3 (source available), Free tier with limited wavetables
- **Type:** Wavetable synthesis
- **Parameters:** ~200+ (oscillators, filters, envelopes, LFOs, effects, modulation matrix)
- **Strengths:** Rivals Serum in capability. Animated modulation, flexible routing, stunning UI. Massive preset community. Wavetable import/export.
- **Weaknesses:** Free tier limits wavetable count. Not fully headless-friendly (heavy GUI). Source build can be complex.

#### Surge XT (Hybrid Synthesizer)
- **Repository:** https://github.com/surge-synthesizer/surge
- **License:** GPLv3
- **Type:** Hybrid (wavetable + FM + subtractive + additive)
- **Parameters:** ~350 parameters
- **Strengths:** Most versatile free synth. Multiple synthesis engines in one plugin. Massive built-in preset library (2800+). Full MPE support. Active open-source community. Excellent for research due to clean codebase.
- **Weaknesses:** Complex parameter space makes automated programming harder. Heavy CPU for some modes.

#### Dexed (FM Synthesizer)
- **Repository:** https://github.com/asb2m10/dexed
- **License:** GPLv3
- **Type:** FM synthesis (Yamaha DX7 emulation)
- **Parameters:** 155 parameters (6 operators, each with ~22 params + global)
- **Strengths:** Faithful DX7 recreation. Can load original DX7 SysEx patches (thousands available online). Well-understood parameter space (academic papers exist). Relatively compact parameter space for ML.
- **Weaknesses:** FM-only limits timbral range. Classic 80s sound palette. No built-in effects.

### 2.2 Tier 2: Samplers and Orchestral

#### sfizz (SFZ Sampler)
- **Repository:** https://github.com/sfztools/sfizz-ui
- **Website:** https://sfz.tools/sfizz/
- **License:** BSD 2-Clause
- **Formats:** VST3, AU, LV2, JACK standalone
- **Strengths:** Open-source SFZ player. Hot-reload for instrument design. Streaming sample loading (low RAM). BSD license allows commercial/proprietary use. SFZv1 full support, partial SFZv2.
- **Weaknesses:** Sound quality depends entirely on loaded SFZ libraries. Not a synthesizer.

#### VSCO 2 Community Edition (Orchestral Samples)
- **Website:** https://versilian-studios.com/vsco-community/
- **Repository:** https://github.com/sgossner/VSCO-2-CE
- **License:** CC0 (Public Domain)
- **Content:** 3,152 samples / 3.2 GB. Chamber strings, woodwinds, brass, percussion, rare instruments.
- **Formats:** SFZ, Kontakt, VSTi/AU, EXS24
- **Strengths:** Public domain - zero restrictions. Good orchestral coverage. Intimate chamber sound.
- **Weaknesses:** Limited articulations per instrument. Not Hollywood scale. Dry recordings (need reverb).

#### Spitfire BBC Symphony Orchestra Discover / Spitfire Symphony Orchestra Discover
- **Website:** https://www.spitfireaudio.com/bbc-symphony-orchestra-discover
- **License:** Free (proprietary, requires Spitfire account + app)
- **Content:** 34 instruments (BBC SO) or 44 instruments with 74 techniques (Spitfire SO, released Nov 2025)
- **Strengths:** World-class recording quality (Maida Vale Studios / Air Studios). Multiple articulations. Professional sound out of the box.
- **Weaknesses:** **Proprietary plugin format** - runs only in Spitfire's own player or Kontakt. Cannot be headlessly automated via standard VST hosting easily. Requires registration and Spitfire Audio app. Not open-source.

#### LABS (Spitfire Audio)
- **Website:** https://www.spitfireaudio.com/pages/discover
- **License:** Free (proprietary)
- **Content:** Dozens of small, curated instrument packs (strings, piano, choir, etc.)
- **Strengths:** Beautiful, production-ready sounds. Simple one-knob interface.
- **Weaknesses:** Same proprietary player limitation as BBC SO. Very limited parameter control. Not suitable for programmatic use.

### 2.3 Free SFZ/SF2 Libraries

| Library | Format | License | Size | Quality | Notes |
|---------|--------|---------|------|---------|-------|
| **VSCO 2 CE** | SFZ/WAV | CC0 | 3.2 GB | Good | Best open license for research |
| **Virtual Playing Orchestra** | SFZ | CC-BY-SA | ~1 GB | Good | Based on Sonatina/VSCO, curated |
| **Sonatina Symphonic Orchestra** | SF2/SFZ | CC-BY | ~500 MB | Decent | Older but widely used |
| **Aegean Symphonic Orchestra** | SF2 | Free | ~300 MB | Decent | Based on VPO2 |
| **SSO (Muse Sounds SF2)** | SF2/SF3 | Research only | ~2 GB | Very Good | Extracted from MuseScore |
| **SFZ Instruments (GitHub)** | SFZ | Various | Varies | Good | Active development, unlooped samples |
| **Salamander Grand Piano** | SFZ | CC-BY | ~1.2 GB | Excellent | Best free piano samples |

### 2.4 Quality-to-Accessibility Tradeoff Assessment

**Best for MIDIForge research pipeline:**

1. **Surge XT** (synthesizer) - Best overall. Open source, diverse synthesis, large parameter space for ML research, active development.
2. **Dexed** (FM synthesizer) - Best for sound matching research. Well-studied parameter space, compact, loads of DX7 patches.
3. **sfizz + VSCO 2 CE** (orchestral/acoustic) - Best open sample playback. BSD + CC0 licenses. Full programmatic control.
4. **Vital** (wavetable) - Best sound quality for electronic/modern production. Massive community.

**Avoid for headless pipeline:** Spitfire products (BBC SO, LABS, Spitfire SO Discover). Despite excellent quality, their proprietary player is not designed for headless/programmatic use.

---

## 3. Differentiable Synthesis

### 3.1 DDSP (Google Magenta)

**Repository:** https://github.com/magenta/ddsp
**Paper:** https://arxiv.org/abs/2001.04643 (ICLR 2020)
**Framework:** TensorFlow/JAX

DDSP provides differentiable versions of standard DSP operations: oscillators, filters, reverb, waveshapers.

**Architecture:**
- Neural network encodes audio features (f0, loudness) into DSP control signals
- Differentiable synthesizer modules (harmonic additive, filtered noise, reverb) produce audio
- Standard backpropagation through the entire chain
- Enables training with just audio (no parameter labels needed)

**Key results:**
- High-quality timbre transfer with minimal data (<15 minutes of audio)
- Interpretable, modular synthesis components
- Real-time inference via DDSP-VST plugin (https://github.com/magenta/ddsp-vst)
- Extrapolation to unseen pitches
- Blind dereverberation

**Limitations:**
- Primarily monophonic (single-voice synthesis)
- Harmonic+noise model limits timbral diversity (no FM, no wavetable)
- TensorFlow dependency (though JAX port exists)

### 3.2 torchsynth

**Repository:** https://github.com/torchsynth/torchsynth
**Paper:** https://arxiv.org/abs/2104.12922
**Framework:** PyTorch

GPU-accelerated modular synthesizer achieving **16,200x faster than realtime** on a single V100.

**Architecture:**
- `SynthModule` components wired together as a modular synth
- Default `Voice` architecture: 2 LFOs, 6 ADSR envelopes, 3 oscillators (sine, square-saw, noise), VCAs, mixers
- Built on PyTorch Lightning for multi-GPU inference
- **Fully differentiable** - gradients flow through all modules

**Key dataset: synth1B1**
- 1 billion synthesizer sounds with corresponding latent parameters
- Generated on-the-fly during training
- 100x larger than any prior audio corpus
- Multi-modal: audio + parameter pairs

**MIDIForge relevance:** Ideal for generating massive training data. The parameter-audio pairs are exactly what we need for training sound matching models.

### 3.3 SynthAX

**Repository:** https://github.com/PapayaResearch/synthax
**Paper:** Presented at AES Convention 155 (2023)
**Framework:** JAX

Fastest differentiable synth: **80,000x faster than realtime** on GPU.

**Architecture:**
- Adapted from torchsynth's Voice architecture (78 parameters)
- Leverages JAX's XLA compilation and massive vectorization
- Integrates with JAX ecosystem: Optax (optimization), evosax/EvoJAX (evolutionary), QDax (quality-diversity)
- Modules: 2 LFOs, 6 ADSRs, sine VCO, square-saw VCO, noise gen, VCAs, mixers

**CTAG (Creative Text-to-Audio Generation):**
- **Repository:** https://github.com/PapayaResearch/ctag
- **Paper:** ICML 2024
- Uses SynthAX as backend to generate audio from text prompts
- Iteratively optimizes 78 synthesizer parameters to match text description
- Produces interpretable, tweakable results (unlike neural audio synthesis)

**MIDIForge relevance:** SynthAX + CTAG demonstrates exactly our text-to-instrument pipeline. The 80,000x speedup makes gradient-based parameter search practical. JAX integration aligns with DawDreamer's JAX support.

### 3.4 DiffMoog

**Repository:** https://github.com/aisynth/diffmoog
**Paper:** https://arxiv.org/abs/2401.12570 (2024)

Most comprehensive differentiable modular synthesizer.

**Architecture:**
- Full modular synthesis: VCOs, VCFs, VCAs, LFOs, envelope generators
- FM and AM modulation (beyond basic subtractive)
- Customizable signal chains (user-defined module graphs)
- Encoder network predicts DiffMoog parameters from input audio
- Novel signal-chain loss function

**Sound matching results:**
- Unsupervised training on unlabeled sounds
- Handles out-of-domain sounds (not generated by DiffMoog)
- Direct input-output audio comparison (no parameter labels needed)

### 3.5 Can We Backpropagate Through Synthesis?

**Yes, with caveats:**

| Approach | Differentiable? | Speed | Fidelity | Notes |
|----------|----------------|-------|----------|-------|
| DDSP | Full | Fast | Medium | Harmonic+noise only |
| torchsynth | Full | 16,200x RT | Medium | Modular subtractive |
| SynthAX | Full | 80,000x RT | Medium | Same as torchsynth, JAX |
| DiffMoog | Full | Moderate | High | FM + subtractive |
| Real VST plugins | **No** | 1x RT | **Highest** | Black-box, non-differentiable |

### 3.6 Neural Surrogate Models for Non-Differentiable VSTi

Since real VST plugins are black boxes (compiled C++ code), we cannot backpropagate through them directly. Solutions:

1. **Supervised surrogate training:**
   - Generate (parameter, audio) pairs by randomly sampling VST parameter space
   - Train a neural network to approximate the VST's input-output mapping
   - Use the surrogate for gradient-based optimization
   - **Paper:** "Automatic Programming of VST Sound Synthesizers Using Deep Networks" (Yee-King, Fedden, 2018) - https://ieeexplore.ieee.org/document/8323327/

2. **Audio Spectrogram Transformer matching:**
   - Train AST model on synthetic dataset from target VST
   - Predict parameters directly from audio spectrograms
   - **Paper:** "Synthesizer Sound Matching Using Audio Spectrogram Transformers" (2024) - https://arxiv.org/abs/2407.16643

3. **Perceptual-Neural-Physical (PNP) loss:**
   - Linearize the effect of synthesis parameters on auditory features
   - 100x speedup over full DDSP gradient descent
   - Hybrid: perceptual relevance + computational efficiency

4. **InverSynth approach:**
   - Strided CNN architecture predicting VST parameters from log-STFT spectrograms
   - End-to-end from raw audio to parameter domain
   - **Paper:** https://www.researchgate.net/publication/336229283

5. **Evolutionary/black-box optimization:**
   - CMA-ES, genetic algorithms operating on VST parameter space
   - No gradients needed, but slower convergence
   - SynthAX integrates with evosax for this approach

**MIDIForge strategy:** Use differentiable synths (SynthAX/torchsynth) for initial training, then transfer to real VSTi via surrogate models or evolutionary optimization.

---

## 4. VSTi Parameter Spaces

### 4.1 Dimensionality

| Synthesizer | Parameters | Type | Notes |
|-------------|-----------|------|-------|
| Dexed (DX7) | 155 | FM | 6 operators x ~22 params + global |
| SynthAX Voice | 78 | Modular | 2 LFO + 6 ADSR + 3 VCO + mixers |
| Surge XT | ~350 | Hybrid | Multiple scenes, oscillators, effects |
| Vital | ~200+ | Wavetable | Osc + filter + mod matrix + FX |
| Serum (commercial) | ~200 | Wavetable | Reference point |
| Massive X (commercial) | ~500+ | Wavetable/hybrid | Complex routing |
| Omnisphere (commercial) | 1000+ | Multi-engine | Most complex commercial synth |

**Typical ranges:** 78 (minimal modular) to 1000+ (commercial flagships). Most research focuses on 100-300 parameter synths.

### 4.2 Parameter Space Challenges

- **Mixed types:** Continuous (cutoff frequency), discrete (waveform selection), boolean (on/off), categorical (filter type)
- **Conditional parameters:** Many parameters only matter when certain modules/modes are active
- **Non-linear interactions:** Small changes in FM ratio create huge timbral shifts
- **Perceptual non-uniformity:** Equal parameter distances != equal perceptual distances
- **Multi-modality:** Many different parameter settings produce similar sounds

### 4.3 Dimensionality Reduction Approaches

#### PCA (Principal Component Analysis)
- Applied to preset collections to find dominant variation axes
- Typically 10-20 components capture 80%+ of preset variation
- **Limitation:** Linear method misses non-linear timbral relationships

#### VAE (Variational Autoencoder)
- **Key paper:** "Improving Synthesizer Programming from VAE Latent Space" - https://gwendal-lv.github.io/preset-gen-vae/
- **Repository:** https://github.com/gwendal-lv/preset-gen-vae
- Encode presets as Gaussian distributions in latent space
- Latent interpolation produces meaningful timbral transitions
- Tested on Dexed (155 params -> 128-512 latent dims)

#### Timbre-Regularized Auto-Encoders (SPINVAE)
- **Paper:** https://gwendal-lv.github.io/spinvae2/
- Multi-head self-attention learns timbre-aligned latent representations
- Latent interpolation surpasses naive parameter interpolation
- Enables extrapolation beyond training presets

#### Neural Proxy / Surrogate Models
- Train small networks to map from compact latent space to full parameter space
- Can incorporate perceptual loss (audio similarity) during training
- Enable gradient-based search in low-dimensional space while outputting high-dimensional VST parameters

### 4.4 MIDIForge Strategy for Parameter Spaces

1. **Start with Dexed (155 params):** Well-studied, compact, rich literature
2. **Use VAE to learn 32-64 dim latent space** from existing preset collections
3. **Train audio-conditioned decoder** that maps (target_audio, latent_code) -> VST_params
4. **Scale to Surge XT (~350 params)** using transfer learning on latent structure

---

## 5. AI Mixing/Mastering

### 5.1 Commercial Services

#### LANDR
- **Website:** https://www.landr.com/
- **Established:** 2014 (Queen Mary University of London roots)
- **Technology:** Synapse mastering engine - AI analyzes audio features, custom-builds mastering chain
- **Offering:** Cloud API, DAW plugin (Ableton, Pro Tools), web upload
- **Strengths:** Most established player. Real-time preview in DAW. Multiple style profiles.
- **Weaknesses:** Subscription model. Cloud-only processing. Limited transparency into processing chain.

#### iZotope Ozone (now part of Native Instruments)
- **Product:** Ozone 12
- **Technology:** AI-assisted processing modules (EQ, dynamics, stereo imaging, maximizer)
- **Key feature:** Master Assistant - analyzes audio and suggests processing chain
- **Strengths:** Industry standard. Runs locally. Granular manual control after AI suggestion. Individual module quality is excellent.
- **Weaknesses:** Expensive ($249+). Desktop application, not API-accessible. VST plugin (good for DAW integration, harder for headless).

#### RoEx
- **Website:** https://www.roexaudio.com/
- **Technology:** AI mixing and mastering via web platform
- **Key feature:** Unlimited free mastered previews. Pay only for download.
- **Strengths:** Generous free tier. Does not use uploads for AI training. Good quality.
- **Weaknesses:** Web-only. No API for programmatic access (as of 2026).

#### Dolby.io Music Mastering API
- **Docs:** https://docs.dolby.io/media-apis/docs/music-mastering-api-guide
- **Technology:** Cloud API with RESTful interface
- **Key features:** 12+ mastering profiles, stereo enhancement (widening/tightening), intelligent frequency-band analysis
- **Strengths:** **Programmatic API** - best for MIDIForge integration. Professional Dolby audio technology. JSON-based configuration.
- **Weaknesses:** Cloud-only. Costs per API call. Latency for cloud round-trip. Limited customization compared to manual mastering.

### 5.2 Academic Research

#### Key Papers and Projects

- **"Deep Learning and Intelligent Audio Mixing"** (2019) - Survey of DNN-based mixing approaches. https://www.researchgate.net/publication/330967800
- **"Audio Signal Processing in the AI Era"** (MERL, 2025) - https://www.merl.com/publications/docs/TR2025-116.pdf
- **Automatic mixing workshop series** at DAFx/AES conferences
- **Differentiable mixing consoles** - End-to-end trainable signal chains for mixing EQ, compression, reverb

#### Open-Source Tools for Mixing

| Tool | Purpose | Link |
|------|---------|------|
| **pyloudnorm** | ITU-R BS.1770 loudness measurement | https://github.com/csteinmetz1/pyloudnorm |
| **matchering** | Automated audio mastering (reference-based) | https://github.com/sergree/matchering |
| **pedalboard** | Audio effects processing | https://github.com/spotify/pedalboard |
| **auraloss** | Differentiable audio losses for training | https://github.com/csteinmetz1/auraloss |

### 5.3 MIDIForge Integration Strategy

**Phase 1:** Use Pedalboard for basic effects processing (reverb, EQ, compression) with built-in effects.
**Phase 2:** Integrate Dolby.io API for cloud mastering of final renders.
**Phase 3:** Train our own differentiable mixing chain using auraloss + DawDreamer's JAX integration.

---

## 6. Radical Ideas

### Idea A: Neural VSTi Emulator (Differentiable Approximation)

**Concept:** Train a neural network to approximate a specific VSTi's input-output function, creating a differentiable "digital twin."

**Implementation:**
1. Sample 1M+ random parameter configurations from target VSTi (e.g., Surge XT)
2. Render short audio clips for each configuration using DawDreamer
3. Train a conditional neural network: `f(params, MIDI) -> audio spectrogram`
4. The neural surrogate is differentiable - enables gradient-based parameter search
5. Use the surrogate for fast exploration, then validate with real VSTi

**Architecture:** Conditional WaveNet or Diffusion model, with parameter vector as conditioning signal.

**Prior art:** DiffMoog does this for its own modules. The novel step is doing it for arbitrary black-box VSTi.

**Risk:** Fidelity loss. The surrogate will never perfectly match the VSTi. Mitigation: use surrogate only for gradient computation, always render final audio with real VSTi.

### Idea B: Audio-Conditioned VSTi Rendering (Style Reference)

**Concept:** "Make it sound like this reference recording" - given a reference audio clip, automatically find VSTi parameters that produce a similar timbre.

**Implementation:**
1. Audio encoder (pretrained: CLAP, PANNs, or fine-tuned AST) extracts timbre embedding from reference
2. Parameter decoder maps timbre embedding -> VSTi parameter space
3. Iterative refinement: render with predicted params, compare audio, adjust via gradient or evolutionary search
4. Support multiple VSTi backends - find best match across available instruments

**Prior art:** SPINVAE latent interpolation, InverSynth, DiffMoog sound matching. The novel step is working across multiple VSTi (not just one synthesizer).

**Application:** "Orchestrate this MIDI file in the style of [reference track]"

### Idea C: Universal Instrument Adapter

**Concept:** A single model that can drive ANY VSTi, learning per-plugin parameter semantics automatically.

**Implementation:**
1. Meta-learning framework: train on multiple VSTi with different parameter counts/types
2. Learn a universal "instrument embedding space" where similar timbres cluster regardless of source VSTi
3. At inference: given a new VSTi, run a brief calibration phase (random parameter sampling + audio analysis)
4. Map from universal embedding to VSTi-specific parameters via learned adapter layers

**Architecture:** Hypernetwork that generates VSTi-specific parameter decoders based on plugin metadata and calibration samples.

**Challenge:** Parameter semantics vary wildly between plugins. "Filter cutoff" means different things in different contexts.

### Idea D: Full DAW Automation via ReaScript/REAPER

**Concept:** Use REAPER as a headless DAW backend, automated via Python/ReaScript, for complete production workflows.

**Implementation:**
1. **REAPER** as backend: industry-standard DAW with full scripting API
2. **ReaScript API:** 800+ functions for track creation, plugin loading, MIDI editing, mixing, rendering
3. **python-reapy** (https://pypi.org/project/python-reapy/): Pythonic wrapper for REAPER API, works both inside and outside REAPER
4. **Workflow:**
   - Create tracks, load VSTi plugins, insert MIDI items
   - Set plugin parameters, automate mixing (volume, pan, EQ, effects)
   - Render to stems or full mix
   - All driven by AI agent

**Advantage over DawDreamer:** Access to REAPER's full mixing console, automation lanes, tempo maps, time-stretching. Real DAW features vs. a rendering library.

**Limitation:** REAPER must be running (not truly headless, though it can run in background). $60 license (but generous evaluation).

### Idea E: Perceptual Parameter Space Navigation (Original)

**Concept:** Instead of operating in the VSTi's native parameter space, build a perceptual navigation space where distances correspond to human-perceived timbral differences.

**Implementation:**
1. Generate large dataset of (params, audio) pairs from target VSTi
2. Compute perceptual audio embeddings (CLAP, OpenL3, VGGish, or custom)
3. Learn a mapping: perceptual_embedding <-> VSTi_params (bidirectional)
4. Navigate in perceptual space: "brighter," "warmer," "more attack" become vector operations
5. Natural language interface: CLAP text encoder maps descriptions to perceptual vectors

**Novelty:** Combines text-conditioned synthesis (like CTAG) with real VSTi backends. User says "warm analog pad" -> perceptual vector -> VSTi parameters -> real audio.

### Idea F: Ensemble Rendering with Automatic Orchestration (Original)

**Concept:** Given a single-instrument MIDI file, automatically orchestrate it across multiple VSTi, selecting instruments, assigning voices, and mixing.

**Implementation:**
1. **MIDI analysis:** Extract melody, harmony, bass, rhythm from input MIDI
2. **Instrument selection:** AI model (fine-tuned LLM or specialized classifier) selects appropriate instruments from available VSTi pool
3. **Voice assignment:** Allocate MIDI voices to instruments based on range, timbre compatibility, and orchestration rules
4. **Parameter optimization:** Set VSTi parameters per instrument for cohesive ensemble sound
5. **Automatic mixing:** Balance levels, pan positions, reverb sends across the ensemble
6. **Render:** DawDreamer processes all VSTi in parallel, outputs mixed audio

**Training data:** MIDI files from orchestral scores paired with professional recordings. Learn orchestration patterns from classical/film score corpus.

### Idea G: Continuous Preset Evolution (Original)

**Concept:** Treat VSTi presets as a population in an evolutionary system, using quality-diversity algorithms to explore the full space of possible timbres.

**Implementation:**
1. Start with a population of VSTi presets (existing preset banks + random)
2. Define behavior descriptors (spectral centroid, harmonic ratio, attack time, etc.)
3. Use MAP-Elites or CMA-ME to evolve population toward diverse, high-quality coverage
4. SynthAX's evosax integration provides the evolutionary optimization backbone
5. Result: a "timbre atlas" - a structured library of presets covering the full timbral range of each VSTi
6. AI agent selects from atlas based on musical context

**Application:** Pre-compute timbre atlases for each available VSTi. At generation time, selection is near-instant (lookup, not optimization).

---

## 7. Honest Weaknesses

### 7.1 What Free VSTi CANNOT Do vs. Commercial

| Capability | Free VSTi | Commercial (Kontakt, Omnisphere, etc.) |
|-----------|-----------|---------------------------------------|
| **Sample depth** | Limited articulations, fewer round-robins, smaller sample pools | Deep multisampling, 50+ articulations, extensive round-robins |
| **Orchestral realism** | VSCO2 CE sounds thin/dry; limited expression control | East West, Spitfire, Vienna: extremely realistic with extensive expression |
| **Physical modeling** | Minimal options | Pianoteq, SWAM: state-of-the-art physical modeling |
| **Preset quality** | Community-made, inconsistent | Professionally designed, production-ready |
| **Vocal synthesis** | Essentially nothing | Vocaloid, Synthesizer V, Dreamtonics |
| **Guitar/bass realism** | Poor SFZ options | Ample Sound, Orange Tree: very convincing |
| **Ethnic instruments** | Sparse coverage | Extensive specialized libraries |
| **Legato/expression** | Basic or none | Scripted true legato, vibrato control, dynamics layers |

**Bottom line:** Free VSTi are excellent for synthesis (Surge XT, Vital, Dexed) but weak for realistic acoustic instrument emulation. The gap is largest for orchestral strings, vocals, and acoustic guitars.

### 7.2 Rendering Speed

- **DawDreamer:** Faster than realtime for simple chains, but multi-VSTi rendering with effects can be 1-5x realtime
- **Plugin load time:** VST initialization takes 1-10 seconds per plugin (Kontakt-based instruments much slower)
- **Sample loading:** Large sample libraries (BBC SO, Spitfire) can take 30-60 seconds to load
- **Batch rendering:** Not inherently parallelized across CPU cores in DawDreamer (single-threaded per render)
- **GPU acceleration:** Only differentiable synths (torchsynth, SynthAX) benefit from GPU. Real VST plugins are CPU-only
- **Comparison:** A 3-minute orchestral piece with 10 VSTi tracks might take 30-120 seconds to render offline

### 7.3 Plugin Compatibility Issues

- **Headless failures:** Some plugins require a display context/GUI to initialize. May render silence in headless mode.
- **Platform-specific:** macOS AU plugins don't work on Linux. Many commercial VST3s are Windows/macOS only.
- **Sample path dependencies:** Sample-based plugins need absolute paths to sample libraries. Breaks portability.
- **License dongles:** iLok, eLicenser-protected plugins cannot run in cloud/CI environments.
- **Plugin crashes:** Pedalboard docs acknowledge some plugins crash Python without warning. No sandboxing.
- **State management:** VST preset formats vary wildly. FXP/FXB (VST2), vstpreset (VST3), proprietary formats.
- **Version sensitivity:** Plugin updates can change parameter indices, breaking automation scripts.

### 7.4 Architectural Fragility Points

1. **DawDreamer is GPLv3:** Viral license. Any code linking to DawDreamer must also be GPLv3. Limits commercial deployment.
2. **Plugin binary compatibility:** VST plugins are compiled C++ binaries. A macOS ARM build won't work on Linux x86. No cross-compilation.
3. **No standard preset interchange:** No universal format for "send this exact sound to a different plugin."
4. **Differentiable-to-real gap:** Models trained on torchsynth/SynthAX won't directly transfer to real VSTi. The synthesis algorithms differ.
5. **Audio quality ceiling:** Differentiable synths (DDSP, torchsynth) sound "digital" compared to carefully crafted commercial plugins.
6. **MIDI expressivity:** Standard MIDI 1.0 has limited resolution (7-bit CC, no per-note expression). MIDI 2.0 support is nascent.
7. **Evaluation problem:** There's no good automatic metric for "does this sound good in context." Human evaluation is still needed.
8. **Memory scaling:** Loading multiple large sample-based VSTi (each 1-10 GB) requires substantial RAM (32-64 GB+).

### 7.5 What Could Break the Pipeline

- A VSTi update changes parameter ordering -> all trained models become invalid
- DawDreamer drops support for a platform we depend on
- Spitfire/other vendors lock down their plugins further against headless use
- GPU memory limits constrain batch size for differentiable synthesis training
- The "sim-to-real" gap between differentiable synths and real VSTi proves too large to bridge

---

## Summary: Recommended MIDIForge VSTi Stack

| Component | Tool | Role |
|-----------|------|------|
| **Headless VST host** | DawDreamer | Primary rendering engine |
| **Effects processing** | Pedalboard | Post-processing, FX chains |
| **Synth (wavetable)** | Vital / Surge XT | Electronic sounds |
| **Synth (FM)** | Dexed | Sound matching research baseline |
| **Sampler** | sfizz + VSCO 2 CE | Acoustic/orchestral instruments |
| **Differentiable synth** | SynthAX (JAX) | Gradient-based parameter search |
| **Training data gen** | torchsynth | Massive audio-parameter datasets |
| **Sound matching** | DiffMoog architecture | Audio-to-params model |
| **Mastering API** | Dolby.io | Programmatic mastering |
| **DAW automation** | REAPER + python-reapy | Full production pipeline (optional) |

---

## Key References

### Tools and Libraries
- DawDreamer: https://github.com/DBraun/DawDreamer
- Pedalboard: https://github.com/spotify/pedalboard
- RenderMan: https://github.com/fedden/RenderMan
- sfizz: https://github.com/sfztools/sfizz-ui
- torchsynth: https://github.com/torchsynth/torchsynth
- SynthAX: https://github.com/PapayaResearch/synthax
- DiffMoog: https://github.com/aisynth/diffmoog
- DDSP: https://github.com/magenta/ddsp
- DDSP-VST: https://github.com/magenta/ddsp-vst
- CTAG: https://github.com/PapayaResearch/ctag
- SpiegeLib: https://github.com/spiegelib/spiegelib
- VSCO 2 CE: https://github.com/sgossner/VSCO-2-CE
- python-reapy: https://pypi.org/project/python-reapy/
- matchering: https://github.com/sergree/matchering
- auraloss: https://github.com/csteinmetz1/auraloss
- preset-gen-vae: https://github.com/gwendal-lv/preset-gen-vae

### Papers
- DDSP (ICLR 2020): https://arxiv.org/abs/2001.04643
- torchsynth (synth1B1): https://arxiv.org/abs/2104.12922
- DiffMoog (2024): https://arxiv.org/abs/2401.12570
- CTAG (ICML 2024): https://arxiv.org/abs/2406.00294
- Audio Spectrogram Transformer Sound Matching: https://arxiv.org/abs/2407.16643
- InverSynth: https://www.researchgate.net/publication/336229283
- VST Auto-Programming (IEEE 2018): https://ieeexplore.ieee.org/document/8323327/
- SPINVAE Latent Interpolation: https://gwendal-lv.github.io/spinvae2/
- VAE Preset Generation: https://gwendal-lv.github.io/preset-gen-vae/
- Timbre Style Transfer (2024): https://pmc.ncbi.nlm.nih.gov/articles/PMC11323124/
- Audio Control + Style Transfer via Latent Diffusion: https://arxiv.org/abs/2408.00196

### Industry
- VST 3.8.0 MIT License: https://www.steinberg.net/press/2025/vst-3-8/
- Dolby.io Mastering API: https://docs.dolby.io/media-apis/docs/music-mastering-api-guide
- Surge XT: https://surge-synthesizer.github.io/
- Vital: https://vital.audio/
- Spitfire BBC SO Discover: https://www.spitfireaudio.com/bbc-symphony-orchestra-discover
- REAPER ReaScript: https://www.reaper.fm/sdk/reascript/reascript.php
