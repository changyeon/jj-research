# Agent 3: VSTi Engineering — AI-Driven Instrument Selection, Parameter Control & Audio Rendering

## Executive Summary

This report covers the full landscape of VSTi technology relevant to MIDIForge: headless VST hosting frameworks, free/open-source instruments, differentiable synthesis, parameter space navigation, AI mixing/mastering, and radical ideas for next-generation audio rendering pipelines. The October 2025 MIT relicensing of VST3 is a watershed moment that fundamentally changes what's possible for open-source audio research.

---

## 1. Headless VST Hosting

The core requirement: load VSTi plugins programmatically, set parameters, feed MIDI, capture audio — all without a GUI.

### 1.1 DawDreamer

- **Repo**: https://github.com/DBraun/DawDreamer
- **Docs**: https://dirt.design/DawDreamer/
- **Language**: Python (C++ backend via JUCE + nanobind)
- **Platforms**: macOS (ARM/Intel), Windows, Linux, Google Colab, Docker
- **Python**: 3.11, 3.12 (PyPI: `pip install dawdreamer`)
- **Current version**: 0.8.4

**Key capabilities**:
- Full VST2/VST3 instrument and effect hosting
- Directed acyclic graph (DAG) of audio processors
- Parameter automation with sample-level precision
- FAUST integration for custom DSP
- JAX integration for differentiable audio graphs
- MIDI file loading and playback through instruments
- Offline (faster-than-realtime) rendering

**Why it's the top choice for MIDIForge**: DawDreamer is the most feature-complete Python VST host. Its DAG architecture maps directly to our pipeline (MIDI → VSTi → effects → mix → output). The JAX integration opens a path toward differentiable rendering. Battle-tested in academic research.

**Limitations**: No real-time streaming (offline only). Some plugins with aggressive copy protection may refuse to load headless. Documentation is adequate but not exhaustive.

### 1.2 Pedalboard (Spotify)

- **Repo**: https://github.com/spotify/pedalboard
- **Docs**: https://spotify.github.io/pedalboard/
- **Language**: Python (C++ backend via JUCE + pybind11)
- **Platforms**: macOS, Windows, Linux
- **Python**: 3.10–3.14
- **Current version**: 0.9.22

**Key capabilities**:
- VST3 and Audio Unit plugin hosting
- Built-in effects (Reverb, Compressor, Chorus, Delay, etc.)
- Streaming audio I/O (`AudioStream`)
- Efficient audio file reading/writing (MP3, FLAC, OGG, WAV)
- TensorFlow integration for ML data augmentation
- Thread-safe, designed for batch processing at scale

**Why it matters**: Spotify uses this internally for ML data augmentation and powers features like AI DJ and AI Voice Translation. It's extremely well-maintained and performant. The built-in effects are useful for quick mixing chains without needing external plugins.

**Limitations**: VSTi (instrument) support is more limited than effect hosting — `load_plugin()` works but MIDI routing requires more manual setup. Not designed for complex multi-track DAW-like workflows.

### 1.3 RenderMan

- **Repo**: https://github.com/fedden/RenderMan
- **Language**: C++ with Python bindings (JUCE + Maximilian)
- **Platforms**: macOS, Linux (Windows experimental)

**Key capabilities**:
- Command-line VSTi host
- Get/set all synthesizer parameters
- Random patch generation
- Audio feature extraction (MFCC, FFT, RMS)
- WAV file output

**Why it matters**: RenderMan was purpose-built for automatic synthesizer programming research. It's the backend for SpiegeLib (https://spiegelib.github.io/spiegelib/), a higher-level library for synthesizer sound matching.

**Limitations**: Less actively maintained than DawDreamer/Pedalboard. VST2 only. Limited to single-plugin rendering (no effect chains or multi-track).

### 1.4 JUCE Headless (Custom)

- **Framework**: https://juce.com/
- **Forum discussion**: https://forum.juce.com/t/headless-vst-host/19025

**Key capabilities**:
- Full VST2/VST3/AU/CLAP hosting via `AudioPluginInstance`
- `JUCE_AUDIOPROCESSOR_NO_GUI=1` for headless builds
- Complete control over audio routing, buffering, sample rates
- Tracktion Engine adds multi-track/timeline support

**Why it matters**: Maximum flexibility. If DawDreamer or Pedalboard can't do something, a custom JUCE host can. The `jucebouncer` project (https://github.com/bpartridge/jucebouncer) demonstrates a headless web service for VST rendering.

**Limitations**: Requires C++ development. Some plugins render silence in headless mode (they check for GUI context). Linux builds may need X11 dependencies even for headless operation.

### 1.5 VST 3.8.0 MIT License (October 2025)

- **Press release**: https://www.steinberg.net/press/2025/vst-3-8/
- **SDK**: https://www.steinberg.net/developers/vstsdk/
- **Forum**: https://forums.steinberg.net/t/vst-3-8-0-sdk-released/1011988

**What changed**: On October 20, 2025, Steinberg released the VST3 SDK under the **MIT license**, replacing the previous dual GPL/proprietary license.

**Implications for MIDIForge**:
1. **No more license agreements**: Previously, distributing VST3 hosts required signing Steinberg's license. Now it's fully permissive.
2. **Commercial use unrestricted**: MIT allows embedding in any product, commercial or otherwise.
3. **Fork-friendly**: We can modify the SDK without legal concerns.
4. **Ecosystem boost**: Expect more open-source VST3 hosts and tools to emerge.
5. **MIDI 2.0 support**: VST 3.8 improves MIDI 2.0 integration.
6. **ASIO also MIT**: Steinberg also MIT-licensed the ASIO SDK, simplifying audio I/O on Windows.

This is transformative. The previous licensing was a significant barrier to open-source VST tooling. With MIT, the entire ecosystem opens up.

---

## 2. Free VSTi for Research

### Tier 1: Studio-Quality Open Source Synthesizers

| Instrument | Type | License | Formats | URL |
|---|---|---|---|---|
| **Vital** | Wavetable | GPLv3 | VST2/3, AU, CLAP, Standalone | https://vital.audio/ / https://github.com/mtytel/vital |
| **Surge XT** | Hybrid | GPLv3 | VST3, AU, CLAP, LV2 | https://surge-synthesizer.github.io/ / https://github.com/surge-synthesizer/surge |
| **Dexed** | FM (DX7) | GPLv3 | VST3, AU, CLAP, Standalone | https://asb2m10.github.io/dexed/ / https://github.com/asb2m10/dexed |

**Vital**: 3 wavetable oscillators, 32 filter types, spectral warping. The free tier has full synthesis capabilities; paid tiers add presets and text-to-wavetable. Exceptional sound quality — competitive with Serum. **Best for**: pads, leads, basses, electronic textures.

**Surge XT**: 12 oscillator algorithms, 14+ filter types, massive modulation engine, built-in effects, MPE/microtuning/OSC support. The most versatile free synth available. **Best for**: any synthesis task, sound design, experimental textures.

**Dexed**: Faithful Yamaha DX7 emulation with multiple engine modes. Loads original DX7 SysEx patches (thousands available free online). **Best for**: FM sounds, electric pianos, bells, classic synth tones.

### Tier 2: Sample-Based Orchestral Libraries

| Library | Type | License/Cost | Format | URL |
|---|---|---|---|---|
| **BBC SO Discover** | Full Orchestra (34 instruments) | Free (registration) | Spitfire Player | https://www.spitfireaudio.com/bbc-symphony-orchestra-discover |
| **Spitfire Symphony Orchestra Discover** | Full Orchestra (44 instruments) | Free | Spitfire Player | https://www.spitfireaudio.com/products/spitfire-symphony-orchestra-discover |
| **LABS / Splice INSTRUMENT** | Various (65+ packs) | Free | VST2/3, AU, AAX | https://labs.spitfireaudio.com/ |
| **VSCO2 CE** | Chamber Orchestra | CC0 (Public Domain) | SFZ, WAV, Kontakt | https://versilian-studios.com/vsco-community/ / https://github.com/sgossner/VSCO-2-CE |
| **Sonatina Symphonic Orchestra** | Full Orchestra | CC-BY | SFZ | https://github.com/peastman/sso |

**Best quality-to-accessibility tradeoff**:
- For **synthesizers**: **Surge XT** wins. Fully open-source, GPLv3, enormous parameter space, active community.
- For **orchestral**: **BBC SO Discover / Spitfire SSO Discover** wins on quality. But they use Spitfire's proprietary player — not ideal for headless automation.
- For **headless orchestral**: **VSCO2 CE** (CC0) + **sfizz** is the best option. SFZ format + open-source player = full programmatic control.

### Tier 3: SFZ/SF2 Samplers and Libraries

**sfizz** (https://github.com/sfztools/sfizz): Open-source SFZ engine with C/C++ API, VST3/LV2/AU output. Supports SFZv1, partial SFZv2. Critical for headless sample playback.

**Key free SFZ/SF2 libraries**:
- VSCO2 CE (CC0, 1.9 GB, orchestral)
- Sonatina Symphonic Orchestra (CC-BY, SFZ, orchestral)
- Virtual Playing Orchestra (https://virtualplaying.com/virtual-playing-orchestra/)
- SFZ Instruments collection (https://sfzinstruments.github.io/)
- Free sample libraries with SFZ (https://github.com/lotkey/free-sample-libraries-sfz)
- Muse Sounds SF2/SF3 (https://github.com/CarlGao4/Muse-Sounds — research only)

---

## 3. Differentiable Synthesis

### 3.1 DDSP (Differentiable Digital Signal Processing)

- **Paper**: https://arxiv.org/abs/2001.04643
- **Repo**: https://github.com/magenta/ddsp
- **Review**: https://www.frontiersin.org/articles/10.3389/frsip.2023.1284100/full
- **DDSP-VST**: https://github.com/magenta/ddsp-vst

**Architecture**: Neural network encoder → DSP decoder (harmonic additive synthesizer + filtered noise + reverb). All components are differentiable, enabling end-to-end training with reconstruction loss on audio.

**Can we backprop through synthesis?** YES — this is DDSP's entire point. The key insight is using differentiable DSP modules (oscillator banks, FIR filters, reverb) as the decoder instead of a neural vocoder. Gradients flow through the entire signal chain.

**Strengths**: Dramatically reduced parameter counts vs. autoregressive models. Real-time inference possible. Preserves pitch/dynamics nuances. Models trained on ~10 minutes of monophonic audio.

**Weaknesses**: Best for monophonic, harmonic instruments. Struggles with percussion, noise-heavy sounds, polyphonic material. The DDSP-SFX extension partially addresses transients.

### 3.2 torchsynth

- **Repo**: https://github.com/torchsynth/torchsynth
- **Paper**: https://arxiv.org/abs/2104.12922
- **Docs**: https://torchsynth.readthedocs.io/

**Performance**: 16,200x faster than realtime on GPU (714 MHz throughput). Modular synth architecture in PyTorch — fully differentiable.

**Modules**: Oscillators (sine, saw, square, FM), filters, envelopes, LFOs, noise generators, VCAs. Modular routing.

**Key advantage**: Batch synthesis on GPU. Generate millions of sounds with parameter labels for training data. Comes with synth1K1 dataset.

**Weaknesses**: Sound quality is functional but not studio-grade. Limited to subtractive/FM synthesis — no wavetable, no sampling.

### 3.3 SynthAX

- **Repo**: https://github.com/PapayaResearch/synthax
- **Paper**: https://mcherep.github.io/docs/synthax.pdf
- **PyPI**: `pip install synthax`

**Performance**: 90,000x faster than realtime — up to 9x faster than torchsynth. Built on JAX, leverages XLA compilation and hardware acceleration.

**API**: Based on torchsynth's API for easy migration. Modular synthesizer with oscillators, filters, envelopes, LFOs.

**Key advantage**: JAX ecosystem integration (Flax, Optax, jax.grad). Used by CTAG (Creative Text-to-Audio Generation) for text-conditioned synthesis.

**Weaknesses**: Smaller community than PyTorch-based tools. JAX has steeper learning curve.

### 3.4 DiffMoog

- **Paper**: https://arxiv.org/abs/2401.12570
- **Repo**: https://github.com/aisynth/diffmoog

**Architecture**: Differentiable modular synthesizer modeled on analog Moog-style architecture. Includes oscillators, FM/AM modulation, LFOs, filters, envelope shapers. Users define custom signal chains.

**Sound matching framework**: Encoder network predicts DiffMoog parameters from input audio. Novel signal-chain loss function. Wasserstein loss shown superior for frequency estimation.

**Key advantage**: Most realistic differentiable synth — comprehensive module set matches commercial instruments. Unsupervised learning for sound replication.

### 3.5 Can We Backprop Through Non-Differentiable VSTi?

**The fundamental problem**: Real VSTi plugins (Vital, Surge XT, Kontakt) are black boxes — we can't compute gradients through them.

**Solutions**:

1. **Neural surrogate/proxy models**: Train a neural network to approximate the VSTi's input→output mapping, then differentiate through the surrogate.
   - Recent work (2025): "Neural Proxies for Sound Synthesizers" (https://arxiv.org/abs/2509.07635) — trains neural networks to map presets to audio embeddings from pretrained models. Enables audio embedding loss for black-box synthesizer programming.
   - Architectures tested: feedforward, recurrent, transformer-based models.

2. **Gradient-free optimization**: Evolutionary strategies, CMA-ES, reinforcement learning to navigate parameter space without gradients.

3. **Hybrid approach**: Use differentiable synth for training, transfer learned representations to control real VSTi at inference time.

---

## 4. VSTi Parameter Spaces

### 4.1 Dimensionality

| Synthesizer | Approximate Parameters | Notes |
|---|---|---|
| Dexed (DX7) | 155 | 6 operators × ~20 params + global |
| Vital | ~300 | 3 oscillators + extensive modulation |
| Surge XT | ~400+ | 3 oscillators × 12 algorithms + FX |
| Serum (commercial) | ~200 | 2 wavetable oscillators + FX |
| Kontakt (sampler) | Variable (100-1000+) | Depends on instrument script |
| Omnisphere (commercial) | 1000+ | Multi-layer, massive modulation |

### 4.2 The Curse of Dimensionality

Most parameters interact non-linearly. Many parameter combinations produce silence or noise. The "useful" manifold of good-sounding presets is a tiny fraction of the full space.

### 4.3 Dimensionality Reduction Approaches

**PCA/Linear methods**:
- Simple, fast, interpretable
- Captures coarse structure but misses non-linear relationships
- Useful as baseline or preprocessing step

**Variational Autoencoders (VAE)**:
- "Improving Synthesizer Programming from Variational Autoencoders Latent Space" (https://gwendal-lv.github.io/preset-gen-vae/)
- Learns a smooth latent space where interpolation produces valid presets
- Attribute-based regularization aligns latent dimensions with perceptual qualities (brightness, warmth, etc.)
- Enables preset interpolation: encode two presets → interpolate in latent space → decode to new preset

**Neural proxies**:
- InverSynth (https://arxiv.org/abs/1812.06349): CNN predicts synthesizer parameters from audio spectrograms
- SerumRNN: Step-by-step VST effect programming via RNN
- Audio Spectrogram Transformer for sound matching (2024): https://arxiv.org/abs/2407.16643
- SpiegeLib framework for automatic synth programming: https://spiegelib.github.io/spiegelib/

**Practical recommendation for MIDIForge**: Use a two-stage approach:
1. **Coarse selection**: Categorical (instrument family → specific VSTi → preset category)
2. **Fine-tuning**: VAE-encoded parameter space for continuous adjustment within a preset neighborhood

---

## 5. AI Mixing and Mastering

### 5.1 Commercial Services

| Service | Type | Key Feature | URL |
|---|---|---|---|
| **LANDR** | Cloud API + DAW Plugin | Established since 2014, streaming-ready masters | https://www.landr.com/ |
| **iZotope Ozone 12** | DAW Plugin | AI-assisted EQ/compression/limiting, Tonal Balance Control | https://www.izotope.com/ |
| **RoEx** | Cloud API | Research-backed (Queen Mary University), mixing AND mastering | https://www.roexaudio.com/ |
| **Dolby.io** | Cloud API | Music Mastering API, used by SoundCloud/UnitedMasters | https://docs.dolby.io/media-apis/docs/music-mastering-api-guide |

### 5.2 Research Landscape

**Key academic work**:
- Automatic mixing/mastering has roots at Queen Mary University of London (both LANDR and RoEx have connections here)
- Deep learning approaches to automatic mixing: learning EQ curves, compression settings, spatial positioning from reference tracks
- Differentiable mixing consoles: parameterize an entire mix (levels, panning, EQ, compression, reverb sends) and optimize against a reference

**What's available via API for MIDIForge**:
- **Dolby.io Music Mastering API**: REST API, supports loudness management, dynamic EQ, stereo enhancement, multiple mastering profiles. Pay-per-use. Proven at scale (millions of minutes processed).
- **RoEx API**: AI mixing and mastering. Research pedigree.
- **LANDR API**: Mastering with genre-aware processing.

### 5.3 Practical Integration

For MIDIForge, the most pragmatic approach:
1. **Mixing**: Use Pedalboard/DawDreamer with rule-based or learned mixing parameters (levels, panning, EQ, reverb sends per track)
2. **Mastering**: Send the stereo mix to Dolby.io or RoEx API for final processing
3. **Long-term**: Train a differentiable mixing network that learns from professional reference tracks

---

## 6. Radical Ideas

### 6.1 Neural VSTi Emulator (Differentiable Approximation)

**Concept**: Train a neural network to approximate the audio output of a specific VSTi given its parameters and MIDI input. The neural emulator is differentiable, enabling gradient-based optimization of VSTi parameters toward a target sound.

**Architecture**:
- Input: VSTi parameters (normalized vector) + MIDI sequence (pitch, velocity, timing)
- Model: Conditional neural audio codec / DDSP-style decoder
- Output: Audio waveform or mel spectrogram
- Training data: Render thousands of random parameter/MIDI combinations through the real VSTi via DawDreamer

**Why it's radical**: Turns any black-box VSTi into a differentiable module. Enables end-to-end optimization from "I want this sound" to specific Surge XT parameter values.

**Feasibility**: HIGH for synths with <500 parameters. The neural proxy paper (2025) already demonstrates this for preset embeddings. Full waveform synthesis is harder but tractable with RAVE/DDSP architectures.

### 6.2 Audio-Conditioned VSTi Rendering (Style Reference)

**Concept**: Given a reference audio clip (e.g., "I want it to sound like this piano recording"), automatically find VSTi + parameters + effects chain that best reproduces the timbre/style.

**Pipeline**:
1. Extract audio embeddings from reference (CLAP, LAION-CLAP, or PANNs)
2. Neural proxy maps embedding → VSTi parameter space
3. Render with real VSTi, compare, iterate (CMA-ES or gradient-based if using neural emulator)

**Existing work**:
- RAVE (https://github.com/acids-ircam/RAVE): Real-time timbre transfer via VAE
- Scyclone (https://github.com/Torsion-Audio/Scyclone): Neural timbre transfer VST plugin
- TransPlayer (CMU): Timbre style transfer with flexible control
- DDSP timbre transfer: Core capability of DDSP — morph any audio into trained instrument

**Why it's radical**: Users describe sound by example, not by twiddling 300 knobs. The system acts as an AI sound designer.

### 6.3 Universal Instrument Adapter

**Concept**: A single neural interface that maps a high-level "instrument description" (text, audio reference, or embedding) to the specific parameter space of ANY loaded VSTi.

**Architecture**:
- Shared encoder: Maps text/audio/embedding to a universal instrument representation
- Per-VSTi decoder heads: Small networks that map universal representation → specific VSTi parameters
- Meta-learning: Train decoder heads with few-shot learning so new VSTi can be added with minimal data

**Why it's radical**: Decouples creative intent from technical implementation. "Warm analog pad" maps to Vital wavetable settings OR Surge XT subtractive settings, whichever VSTi is loaded.

### 6.4 REAPER + ReaScript for Full DAW Automation

**Concept**: Use REAPER (https://www.reaper.fm/) as the rendering backend with ReaScript (Python/Lua) for full DAW automation.

**ReaScript capabilities**:
- Python, Lua, or EEL2 scripting
- Full REAPER API access: create tracks, insert plugins, set parameters, render audio
- MIDI editing, audio routing, automation curves
- Batch rendering with custom settings

**Why REAPER**:
- $60 license (discounted for academic use), fully functional evaluation
- Extremely lightweight and scriptable
- Supports VST2/3, AU, CLAP, JS effects
- Built-in batch rendering capabilities
- Active scripting community with thousands of scripts

**Pipeline**: MIDIForge generates MIDI + instrument assignments → ReaScript creates REAPER project → inserts VSTi per track → sets parameters → renders audio. This gives us a full professional DAW as our rendering engine.

### 6.5 Perceptual Loss-Guided Rendering (Original Idea)

**Concept**: Instead of matching audio waveforms, optimize VSTi rendering against **perceptual audio metrics** aligned with human listening preferences.

**Implementation**:
- Use CLAP (Contrastive Language-Audio Pretraining) embeddings as the loss space
- Define target: text description ("crisp fingerpicked acoustic guitar with light reverb") → CLAP embedding
- Optimize VSTi parameters to minimize distance in CLAP embedding space
- The loss function captures perceptual similarity, not spectral similarity

**Why it's radical**: Spectral matching often produces technically similar but perceptually different sounds. CLAP embeddings capture semantic audio similarity — "warm," "bright," "punchy" become optimizable targets.

### 6.6 Multi-Agent VSTi Orchestra (Original Idea)

**Concept**: Deploy separate RL agents per instrument track, each specializing in one instrument family. Agents collaborate through a shared "conductor" that coordinates dynamics, timing, and tonal balance.

**Architecture**:
- Per-instrument agents: Observe current mix context + their MIDI part → select VSTi, set parameters, apply effects
- Conductor agent: Observes full mix → sends adjustment signals to per-instrument agents (louder/softer, brighter/darker, more/less reverb)
- Training: MARL (multi-agent reinforcement learning) with reward based on mix quality metrics

**Why it's radical**: Mimics how a real studio session works — each musician makes local decisions, the producer/engineer makes global ones. Scales naturally to any number of tracks.

### 6.7 Streaming Incremental Rendering (Original Idea)

**Concept**: Instead of rendering the full track and then evaluating, render measure-by-measure with intermediate quality checks. If a section sounds wrong, re-render with adjusted parameters before proceeding.

**Pipeline**:
1. Render measure N with current VSTi settings
2. Evaluate against quality model (is this section coherent with previous sections? does it match the intended style?)
3. If below threshold: adjust parameters, re-render measure N
4. If acceptable: proceed to measure N+1, carrying audio context forward

**Why it's radical**: Catches problems early. Allows adaptive rendering where instrument parameters can evolve across the piece (gradual timbral changes, crescendo via parameter curves).

---

## 7. Honest Weaknesses

### 7.1 What Free VSTi CANNOT Do vs. Commercial

| Capability | Free | Commercial | Gap |
|---|---|---|---|
| **Orchestral realism** | VSCO2/BBC SO Discover: decent | Spitfire Pro, CSS, Berlin Series: exceptional | LARGE — legato transitions, round-robins, dynamic layers are vastly superior in commercial libraries |
| **Articulation depth** | Limited articulations per instrument | 20+ articulations per instrument | LARGE — commercial libraries have col legno, sul ponticello, harmonics, measured trills, etc. |
| **Piano quality** | Decent (LABS, Keyzone Classic) | Keyscape, Garritan CFX, Pianoteq | MODERATE — commercial pianos capture pedal resonance, sympathetic strings, hammer noise |
| **Vocal/choir** | Very limited free options | EastWest Hollywood Choirs, Spitfire BHCT | LARGE — realistic choral synthesis barely exists in free space |
| **Guitar** | Ample Guitar (free tier), Orange Tree (paid) | Ample, Impact Soundworks | MODERATE — acceptable for clean tones, weak for nuanced acoustic |
| **Drum/percussion** | MT Power Drumkit, free kits | Superior Drummer 3, Addictive Drums | MODERATE — commercial offers better room mics, bleed, humanization |

### 7.2 Rendering Speed

- **DawDreamer**: ~2-10x realtime for single VSTi rendering (depends on plugin complexity)
- **Pedalboard**: Similar, optimized for batch audio processing
- **Full orchestral render** (20+ tracks, effects, reverb): A 5-minute piece might take 30-120 seconds
- **Differentiable synths** (torchsynth/SynthAX): 16,000-90,000x realtime on GPU, but limited sound palette
- **Bottleneck**: Complex sample libraries (Kontakt-based) are the slowest. Each note triggers disk I/O for sample loading.
- **GPU rendering**: Not supported by traditional VSTi. Only differentiable synths leverage GPU.

### 7.3 Plugin Compatibility Issues

- **Copy protection**: iLok, Steinberg eLicenser, and similar DRM prevent headless loading. Most free plugins don't have this issue, but commercial ones do.
- **GUI dependency**: Some plugins check for a display context and refuse to initialize without one. Workaround: virtual framebuffer (Xvfb on Linux).
- **VST2 sunset**: Many older free plugins are VST2 only. DawDreamer supports VST2; Pedalboard only supports VST3/AU.
- **State management**: Plugin state (presets, internal caches) can be inconsistent across headless reloads. Always set all parameters explicitly rather than relying on saved state.
- **Sample rate mismatches**: Some plugins behave differently at 44.1kHz vs 48kHz vs 96kHz. Must standardize.

### 7.4 What Makes This Approach Fragile

1. **Plugin updates break automation**: VSTi developers can renumber parameters, change ranges, or modify behavior between versions. Any learned parameter mappings become invalid.

2. **The "uncanny valley" of AI orchestration**: Getting 80% of the way to a professional mix is easy. The last 20% (humanization, micro-timing, dynamic phrasing, section balance) is where commercial libraries + human engineers dominate.

3. **No standardized parameter semantics**: "Parameter 47" means different things in different plugins. There's no universal "brightness" or "attack" control. Every VSTi requires custom mapping.

4. **Sample library licensing**: BBC SO Discover is free but cannot be redistributed. VSCO2 CE (CC0) can. If we ship pre-rendered audio, we need to track which libraries allow this.

5. **Headless rendering on cloud/CI**: Docker containers need careful setup (virtual display, audio libraries, plugin paths). GPU acceleration for differentiable synths adds complexity.

6. **Perceptual quality is subjective**: What sounds "good" varies by genre, culture, and individual preference. Hard to define a universal reward signal.

7. **Polyphonic complexity**: Differentiable synths handle monophonic well but struggle with dense polyphonic material (full orchestra, complex chords). Real VSTi handle this natively but aren't differentiable.

---

## Recommended Architecture for MIDIForge VSTi Pipeline

```
MIDI Generation (from upstream agents)
         │
         ▼
┌─────────────────────┐
│  Instrument Router   │  ← AI selects VSTi per track
│  (CLAP embeddings)   │    based on instrument label + style
└─────────┬───────────┘
         │
         ▼
┌─────────────────────┐
│  Parameter Optimizer │  ← VAE latent space navigation
│  (Neural proxy +     │    or gradient-free search
│   CMA-ES fallback)   │
└─────────┬───────────┘
         │
         ▼
┌─────────────────────┐
│  DawDreamer Engine   │  ← Headless VST hosting
│  (VST3 + SFZ via     │    DAG of instruments + effects
│   sfizz)             │
└─────────┬───────────┘
         │
         ▼
┌─────────────────────┐
│  AI Mix Engine       │  ← Pedalboard for effects
│  (levels, EQ, reverb,│    Rule-based + learned mixing
│   panning, compression│
└─────────┬───────────┘
         │
         ▼
┌─────────────────────┐
│  Mastering API       │  ← Dolby.io or RoEx
│  (loudness, stereo,  │
│   final polish)      │
└─────────┴───────────┘
         │
         ▼
    Studio-Quality Audio
```

**Primary stack**: DawDreamer (rendering) + Pedalboard (effects/mixing) + sfizz (SFZ samples) + Surge XT/Vital (synthesis) + VSCO2 CE (orchestral) + Dolby.io (mastering)

**Differentiable path**: SynthAX/torchsynth for gradient-based optimization → transfer learned parameters to real VSTi for final rendering

---

## Key References

### Tools & Libraries
- DawDreamer: https://github.com/DBraun/DawDreamer
- Pedalboard: https://github.com/spotify/pedalboard
- RenderMan: https://github.com/fedden/RenderMan
- sfizz: https://github.com/sfztools/sfizz
- SpiegeLib: https://spiegelib.github.io/spiegelib/
- REAPER ReaScript: https://www.reaper.fm/sdk/reascript/reascript.php

### Free Instruments
- Vital: https://vital.audio/
- Surge XT: https://surge-synthesizer.github.io/
- Dexed: https://asb2m10.github.io/dexed/
- VSCO2 CE: https://versilian-studios.com/vsco-community/
- BBC SO Discover: https://www.spitfireaudio.com/bbc-symphony-orchestra-discover
- LABS: https://labs.spitfireaudio.com/
- SFZ Instruments: https://sfzinstruments.github.io/

### Differentiable Synthesis
- DDSP: https://arxiv.org/abs/2001.04643 / https://github.com/magenta/ddsp
- torchsynth: https://github.com/torchsynth/torchsynth
- SynthAX: https://github.com/PapayaResearch/synthax
- DiffMoog: https://arxiv.org/abs/2401.12570 / https://github.com/aisynth/diffmoog
- RAVE: https://github.com/acids-ircam/RAVE
- DDSP-VST: https://github.com/magenta/ddsp-vst
- Scyclone: https://github.com/Torsion-Audio/Scyclone

### Parameter Space & Sound Matching
- InverSynth: https://arxiv.org/abs/1812.06349
- Neural Proxies for Sound Synthesizers: https://arxiv.org/abs/2509.07635
- VAE for Synthesizer Presets: https://gwendal-lv.github.io/preset-gen-vae/
- Sound Matching with Audio Spectrogram Transformers: https://arxiv.org/abs/2407.16643

### AI Mixing/Mastering
- Dolby.io Music Mastering API: https://docs.dolby.io/media-apis/docs/music-mastering-api-guide
- RoEx: https://www.roexaudio.com/
- iZotope Ozone: https://www.izotope.com/
- LANDR: https://www.landr.com/

### VST3 SDK
- VST 3.8.0 MIT License: https://www.steinberg.net/press/2025/vst-3-8/
- SDK Download: https://www.steinberg.net/developers/vstsdk/

### Differentiable Synthesis Review
- "A review of differentiable digital signal processing for music and speech synthesis": https://www.frontiersin.org/articles/10.3389/frsip.2023.1284100/full
