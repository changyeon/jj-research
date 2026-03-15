# Agent 6: Wildcard Thinker Report — MIDIForge

## Radical, Unconventional, and Cross-Disciplinary Ideas for AI Music Enhancement

---

## 1. Cross-Domain Transfer: Borrowing from Other Fields

### Image Super-Resolution → Audio Super-Resolution

The most mature cross-domain transfer. **AudioSR** (Liu et al., ICASSP 2024) directly applies diffusion-based generative modeling — the same paradigm behind image super-resolution — to audio. It upsamples any audio from 2–16 kHz bandwidth to 24 kHz bandwidth at 48 kHz sample rate. It works as a **plug-and-play module** on top of AudioLDM, FastSpeech2, and MusicGen outputs.

- **[AudioSR paper (arXiv:2309.07314)](https://arxiv.org/abs/2309.07314)**
- **[AudioSR GitHub](https://github.com/haoheliu/versatile_audio_super_resolution)**

Two 2025 follow-ups push efficiency dramatically:
- **FlashSR** — single-step diffusion distillation for audio SR, ~22x faster than AudioSR with competitive quality. Uses adversarial + distribution-matching losses. [arXiv:2501.10807](https://arxiv.org/abs/2501.10807)
- **FLowHigh** (ICASSP 2025) — single-step flow matching tailored for audio SR. State-of-the-art ViSQOL scores. [arXiv:2501.04926](https://arxiv.org/abs/2501.04926), [GitHub](https://github.com/resemble-ai/flowhigh)

**Wildcard Idea**: Chain FlashSR/FLowHigh with MIDIForge — first do quality enhancement (artifact removal, mix improvement), then SR to 48 kHz. The SR step acts as a "polishing pass" that hallucinates plausible high-frequency content the enhancement model might miss.

### Video Frame Interpolation → Audio Temporal Super-Resolution

Video interpolation synthesizes intermediate frames between existing ones. The audio analog: **temporal super-resolution** — recovering time-domain samples between existing ones, or recovering content lost to temporal aliasing.

No direct paper exists applying VFI architectures to audio, but the principle maps cleanly:
- VFI uses motion estimation + warping → audio could use phase estimation + interpolation
- VFI uses learned perceptual losses → audio can use multi-scale STFT losses
- Both operate on structured 2D representations (frames / spectrograms)

**Wildcard Idea**: Use a transformer architecture inspired by video interpolation to predict "missing" audio frames in a spectrogram representation — essentially a learned upsampling in time that goes beyond simple sinc interpolation. Could help smooth AI music artifacts that manifest as temporal glitches.

### AlphaFold-Style Iterative Refinement → Audio Refinement

AlphaFold's key insight: apply the same neural network weights repeatedly (recycling), progressively refining predictions. The diffusion module takes a noisy cloud and iteratively converges to structure.

**Wildcard Idea — "AlphaAudio" Iterative Refinement**:
1. Start with degraded AI-generated audio
2. Predict a "quality structure" (analogous to protein structure) — a target spectrogram
3. Recycle: feed the prediction back through the same network, refining details each pass
4. Use confidence scores per time-frequency bin to focus compute on uncertain regions

This is conceptually different from standard diffusion (which starts from noise). Here you start from a *partially correct* signal and iteratively correct it, with the model learning to identify and fix its own remaining errors. The recycling mechanism means no additional parameters for each refinement step.

### Code Debugging → Audio Debugging

LLM-based code debugging follows a pattern: identify the bug, localize it, generate a fix, verify.

**Wildcard Idea — "Audio Debugger" Pipeline**:
1. **Identify**: Classifier detects artifact types (clipping, aliasing, phase issues, spectral holes, compression artifacts)
2. **Localize**: Attention-based model highlights time-frequency regions containing each artifact
3. **Fix**: Specialized "patch" models for each artifact type (inpainting for spectral holes, de-clipping for clipping, etc.)
4. **Verify**: Quality assessment model confirms fix didn't introduce new artifacts; if it did, loop back

This is essentially treating audio enhancement as a **compositional reasoning** problem rather than a monolithic end-to-end transformation.

---

## 2. Generative Refinement Approaches

### SDEdit for Audio

SDEdit's core principle: add controlled noise to an input, then denoise with a pretrained diffusion model. The noise level controls the trade-off between fidelity to the original and quality improvement.

**Music Boomerang** (Fichtinger et al., SMC 2025) adapts Boomerang sampling (a variant of SDEdit) to audio using Stable Audio Open. Key finding: rhythmic structure is mostly preserved when using local sampling, and the technique enables text-based instrument replacement on monophonic inputs.
- [arXiv:2507.04864](https://arxiv.org/abs/2507.04864)
- [GitHub (boomify)](https://github.com/malex1106/boomify)

**AUDIT** (Audio Editing by Following Instructions with Latent Diffusion Models) uses SDEdit as a baseline for instruction-based audio editing. [arXiv:2304.00830](https://arxiv.org/abs/2304.00830)

**Wildcard Idea — "Calibrated SDEdit for Music"**: The problem with SDEdit for enhancement is finding the right noise level. Too little → artifacts remain. Too much → original content destroyed. Solution: learn a **per-frequency-band, time-varying noise schedule** — add more noise to regions with detected artifacts, less to clean regions. This gives SDEdit surgical precision rather than blanket application.

### Instruction-Following Audio Models

**InstructME** (2023) — instruction-guided music editing and remixing with latent diffusion models. Supports adding, removing, extracting, and replacing instruments. Uses chord progression matrices for melodic harmony. [arXiv:2308.14360](https://arxiv.org/abs/2308.14360)

**AudioEditor** (ICASSP 2025) — training-free diffusion-based audio editing using Null-text Inversion and EOT-suppression.

**SAO-Instruct** — free-form audio editing using natural language instructions.

**Wildcard Idea**: Fine-tune an instruction-following audio model specifically on enhancement instructions: "reduce the muddiness in the low-mids," "bring the vocals forward," "tighten the drums," "add air to the high end." This bridges the gap between automated enhancement and human-directed mixing.

### Audio Inpainting

**MAID** (DDPM-based music inpainting) — fills gaps 200ms–1600ms. [IEEE Xplore](https://ieeexplore.ieee.org/document/10095769/)

**Token-Based Audio Inpainting via Discrete Diffusion** (2025) — uses discrete diffusion over tokenized representations for semantically coherent restoration of gaps up to 750ms. [arXiv:2507.08333](https://arxiv.org/abs/2507.08333)

**NVIDIA's Audio-to-Audio Schrodinger Bridges** — diffusion-based audio restoration for bandwidth extension and inpainting. [GitHub](https://github.com/NVIDIA/diffusion-audio-restoration)

**Wildcard Idea — "Selective Inpainting for Artifact Removal"**: Instead of filling temporal gaps, use inpainting to replace *detected artifact regions*. An artifact detector creates a mask, then the inpainting model regenerates those specific time-frequency regions conditioned on surrounding context. This is surgical rather than global enhancement.

### Consistency Models for Fast Refinement

**AudioLCM** — latent consistency models for audio, achieving quality competitive with multi-step diffusion in just 2 steps. 333x faster than real-time on NVIDIA 4090Ti. [arXiv:2406.00356](https://arxiv.org/abs/2406.00356)

**SoundCTM** — unifies score-based and consistency models, enabling flexible 1-step or multi-step generation. [arXiv:2405.18503](https://arxiv.org/abs/2405.18503)

**MeanAudio** (2025) — MeanFlow-based text-to-audio generator achieving strong quality with single function evaluation. [arXiv:2508.06098](https://arxiv.org/html/2508.06098v1)

**ConsistencyTTA** — 400x computation reduction vs. diffusion baselines while maintaining quality.

**Wildcard Idea**: Use consistency model distillation not for generation, but specifically for **enhancement refinement**. Train a multi-step diffusion model for audio enhancement, then distill to 1–2 steps. This gives you real-time enhancement with diffusion-quality results — critical for DAW plugin deployment.

---

## 3. Multi-Modal Approaches

### Text Prompt Conditioning for Enhancement

**SonicMaster** (Melechovsky et al., 2025) is the first unified generative model for music restoration and mastering with text-based control. It uses flow-matching to map degraded inputs to cleaned, mastered versions guided by natural language prompts like "make the vocals stand out" or "add more brightness."
- [arXiv:2508.03448](https://arxiv.org/abs/2508.03448)
- [GitHub](https://github.com/AMAAI-Lab/SonicMaster)
- [HuggingFace](https://huggingface.co/amaai-lab/SonicMaster)
- [Project page](https://amaai-lab.github.io/SonicMaster/)

This is arguably the **closest existing work to MIDIForge's vision**. Key details:
- Trained on ~25,000 paired degraded/clean tracks from Jamendo
- 19 degradation functions across 5 categories (EQ, dynamics, reverb, amplitude, stereo)
- Text embeddings from frozen FLAN-T5 encoder
- Both automatic and text-guided modes

### Spectrogram Editing with Image Diffusion

**Riffusion** pioneered treating spectrograms as images and using Stable Diffusion for music generation.

**EDMSound** (arXiv:2311.08667) — spectrogram-based diffusion models for efficient, high-quality audio synthesis.

**NVIDIA Audio-SDS** (May 2025) — extends Score Distillation Sampling to audio diffusion models. Uses multiscale spectrogram approach for better high-frequency detail. [MarkTechPost coverage](https://www.marktechpost.com/2025/05/11/nvidia-ai-introduces-audio-sds-a-unified-diffusion-based-framework-for-prompt-guided-audio-synthesis-and-source-separation-without-specialized-datasets/)

**AudioMorphix** (2025) — training-free sound editor that manipulates recordings using reference audio + binary spectrogram masks. [arXiv:2505.16076](https://arxiv.org/html/2505.16076)

**Wildcard Idea — "ControlNet for Audio Enhancement"**: Just as ControlNet adds structural conditioning to image diffusion, create an audio ControlNet where the degraded audio's spectrogram serves as the structural guide, and the diffusion model fills in quality details. The "edge map" analog is the harmonic structure; the "generation" fills in proper timbres, dynamics, and spatial information.

### Sheet Music as Structural Guidance

**MusicGen-Chord** — extends MusicGen by conditioning on chord progressions via multi-hot chroma vectors. [arXiv:2412.00325](https://arxiv.org/html/2412.00325v1)

**MusiConGen** — rhythm and chord control for transformer-based text-to-music generation.

**AIRGen** — integrates frame-level audio controls (drum tracks, chord progressions, piano covers) for content-based manipulation.

**Wildcard Idea — "Score-Guided Enhancement"**: If MIDIForge has access to the original MIDI data (which it does by definition!), use the MIDI score as a structural prior during enhancement. The model knows exactly *what notes should be playing when*, allowing it to:
- Correct timing drift in the rendered audio
- Fix note onset artifacts by knowing precisely when attacks should occur
- Separate overlapping instruments using score-informed source separation
- Add musically appropriate dynamics based on score markings

This is a **massive advantage** over general audio enhancement — MIDIForge has ground truth structural information.

---

## 4. Agentic Systems

### Music Producer Agent with Sub-Agents

The landscape in 2026 includes several agentic music platforms:
- **Producer.ai** — AI music agent platform
- **Soundverse Agent** — cross-tool orchestration linking multiple tools within one conversation
- **Tunee AI** — generates full songs through conversation, learns user preferences
- **SongAgent** — professional AI song agent and music creator

**Wildcard Idea — "MIDIForge Producer Agent"**:

```
+-------------------------------------+
|        PRODUCER AGENT (LLM)         |
|  Orchestrates, reasons, iterates    |
+---------+-----------+---------------+
|         |           |               |
| Analyzer|  EQ/Dyn   |  Spatial      |
|  Agent  |  Agent    |  Agent        |
| Detects |  Per-band |  Stereo,      |
| artifacts| process  |  reverb       |
+---------+-----------+---------------+
|         |           |               |
| Score   | Mastering |  Quality      |
| Align   |  Agent    |  Verify       |
| Agent   |  Final    |  Agent        |
| MIDI<>  |  polish   |  A/B test,    |
| audio   |  loudness |  metrics      |
+---------+-----------+---------------+
```

Each sub-agent is a specialized model. The Producer Agent (an LLM) decides:
- What's wrong with the current audio
- Which sub-agent to invoke
- What parameters to pass
- Whether the result is good enough or needs another pass
- When to stop (avoiding over-processing)

### Self-Play for Audio Enhancement

**SMART** (2025, AES) — uses reinforcement learning with Meta Audiobox Aesthetics ratings to fine-tune piano MIDI models. Key finding: over-optimization significantly reduces diversity. [QuantumZeitgeist coverage](https://quantumzeitgeist.com/using-reinforcement-learning-to-optimize-music-generation-based-on-aesthetic-ratings/)

**Wildcard Idea — "Self-Play Enhancement"**:
1. Enhancement model produces candidate output
2. Critic model scores it on multiple axes (clarity, dynamics, spatial quality, artifact presence, musicality)
3. Enhancement model tries again with critic feedback
4. Iterate until convergence or budget exhaustion
5. Train the enhancement model on successful trajectories (DPO/RLHF-style)

The danger (as SMART shows): over-optimization leads to homogeneous output. Need diversity-preserving constraints.

### Constitutional AI for Music

**Wildcard Idea — "Constitutional Audio"**:

Define a "constitution" of audio quality principles:
- "Audio should not contain clipping or digital distortion"
- "Frequency response should be balanced and genre-appropriate"
- "Stereo image should be coherent and not artificially widened"
- "Dynamic range should preserve musical expression"
- "Reverb should sound natural and not wash out detail"
- "Low end should be tight and defined, not muddy"

Use these principles for AI-feedback-based training:
1. Generate enhancement candidates
2. LLM (with audio understanding) critiques each against the constitution
3. Train on preferred outputs
4. No need for massive human preference data

### Multi-Agent Debate for Enhancement Decisions

**Wildcard Idea**: Have multiple enhancement agents with different "aesthetics" (one prefers warmth, one prefers clarity, one prefers punch) debate the optimal processing chain. A mediator agent synthesizes their arguments. This mirrors how real mixing often involves multiple engineers offering perspectives.

---

## 5. Training Data Strategies

### Degrade Studio Recordings → Create Pairs

**SonicMaster Dataset** (2025) is the gold standard:
- ~580,000 recordings from Jamendo → curated 25,000 high-quality 30-second excerpts
- 19 degradation functions across 5 classes: EQ, dynamics, reverb, amplitude, stereo
- Paired with natural language instructions
- 10 major genre clusters (rock, hip-hop, classical, electronic, etc.)

**Wildcard Idea — "AI-Artifact-Specific Degradation"**: Instead of generic audio degradations, study Suno/Udio artifacts specifically and create degradation functions that *simulate those exact artifacts*:
- Spectral smoothing (AI's tendency to average out fine spectral detail)
- Micro-timing quantization (AI's lack of groove)
- Synthetic reverb artifacts (AI's characteristic "digital sheen")
- Harmonic inconsistency (AI occasionally producing wrong harmonics)
- Vocal "uncanny valley" artifacts (breathiness, sibilance issues)

Train on studio recordings degraded with these Suno/Udio-specific artifacts for maximum domain relevance.

### Cheap vs. Premium VSTi Pairs

**Wildcard Idea**: Render the same MIDI file through:
- Free/cheap VSTis (General MIDI, free soundfonts)
- Premium sample libraries (Spitfire, Native Instruments, EastWest)

This creates paired data where the musical content is identical but the timbral quality differs dramatically. The model learns to upgrade timbres while preserving musical structure.

**Scaling**: With access to MIDI datasets (like the Lakh MIDI Dataset, GiantMIDI-Piano, etc.) and scriptable DAWs, you could generate millions of pairs automatically.

### YouTube Tutorial Before/After

**Wildcard Idea**: Mining mixing/mastering tutorial videos on YouTube for before/after examples. Many producers demonstrate their processing chain, showing the raw vs. mixed version. These are noisy and imperfect but represent *real-world* enhancement examples.

Challenges: alignment, varying quality, copyright. But for learning *what direction enhancement should go*, even weak supervision from this data could be valuable.

### DAW Session Histories

**Wildcard Idea**: Ableton .als files and Logic .logicx files contain the complete processing chain applied to each track. In theory, you could:
1. Render the session at each stage of processing
2. Create a "processing trajectory" — the sequence of decisions a human producer made
3. Train the model on these trajectories

In practice, this is extremely difficult:
- .als/.logicx files are complex XML/binary formats
- You need the actual plugins installed to render
- Session files are rarely shared publicly
- Legal/ethical issues with using private sessions

This idea is seductive but likely **impractical at scale**. A more realistic version: partner with DAW companies (Ableton, Apple, Steinberg) to anonymize and aggregate processing patterns — what EQ curves, compression settings, reverb types are most commonly applied to different instruments.

---

## 6. Production Tricks as Neural Network Objectives

### Per-Frequency-Band Enhancement

**Band-Split RNN** (Luo & Yu) — splits audio into frequency bands, processes each independently, then recombines. Originally for source separation but the architecture maps perfectly to per-band enhancement.
- [arXiv:2209.15174](https://arxiv.org/pdf/2209.15174)

**Multi-Band Spectral Residual VQ (MBS-RVQ)** — quantizes latent representations across different frequency bands for neural audio coding.

**Wildcard Idea**: Process audio in ~8–16 frequency bands, with a specialized enhancement model per band:
- Sub-bass (20–60 Hz): Tighten, remove rumble
- Bass (60–250 Hz): Add warmth, define fundamentals
- Low-mids (250–500 Hz): Reduce muddiness
- Mids (500–2 kHz): Enhance clarity, instrument separation
- Upper-mids (2–4 kHz): Reduce harshness (critical for AI vocals)
- Presence (4–8 kHz): Add definition
- Air (8–16 kHz): Add sparkle, fix rolled-off highs
- Ultra-high (16–24 kHz): Hallucinate plausible content (SR territory)

### Groove Transfer

**Latent Rhythm Transformation** (AES 2025) — uses VAEs + Transformers to adapt the rhythmic "feel" of one drum track to match another's style. Bridges performance realism with production flexibility.
- [Beatoven.ai coverage](https://www.beatoven.ai/blog/presented-at-aes-2025-new-ai-method-reimagines-drum-recording-editing/)

**Wildcard Idea — "Groove Injection for AI Music"**: AI-generated music often has mechanically perfect timing. Extract groove templates from legendary recordings (Motown, James Brown, D'Angelo) and apply micro-timing deviations to AI output. This could transform sterile AI drums into something that actually *swings*.

Implementation: The MIDI data gives exact intended timing. Analyze the rendered audio for timing deviations. If they're too perfect, add learned groove patterns. If they're wrong (AI timing artifacts), correct them.

### Room IR Application

**PromptReverb** (2025) — generates room impulse responses from natural language descriptions using a VAE + conditional diffusion transformer. [arXiv:2510.22439](https://arxiv.org/html/2510.22439)

**Image2Reverb** — cross-modal reverb synthesis from room images. [arXiv:2103.14201](https://ar5iv.labs.arxiv.org/html/2103.14201)

**Wildcard Idea — "Space Injection"**: AI-generated music often sounds "placeless" — it exists in a weird synthetic space. Apply learned room impulse responses to place the music in a convincing acoustic space:
- Jazz → intimate club
- Rock → medium live room
- Classical → concert hall
- Electronic → tight studio/club

Use genre classification to auto-select appropriate spatial treatment.

### Analog Warmth Emulation

Neural approaches are now standard in plugin-land:
- **FURNACE** — real-time neural network modeling of tape, transformer, and tube saturation
- **AnalogX Genesis** — neural network profiles of legendary gear (Neve preamps, tape machines)
- **Cloudmax Breeze HEAT** — neural-powered saturation for tube preamp emulation
- **TAIP** — AI-trained tape processing

**Wildcard Idea — "Learned Analog Character"**: Instead of emulating specific hardware, train a model on the *statistical signature* of analog processing. What distributions of harmonic distortion, dynamic compression, frequency-dependent saturation, and noise floor characterize "analog warmth"? Apply this learned character as a final processing step.

The AI artifact "digital sheen" is partly the *absence* of these analog characteristics. Adding them back may be as important as removing artifacts.

---

## 7. Deployment Strategies

### Real-Time API

**Key constraint**: Enhancement must be fast enough for practical use.

With consistency model distillation (AudioLCM achieving 333x real-time), real-time API enhancement is feasible:
- Chunk audio into overlapping segments
- Process each through a distilled enhancement model
- Crossfade outputs
- Target latency: <1 second per 30-second track

### DAW Plugin (VST3/AU/AAX)

**Current landscape**:
- LANDR Mastering Plugin — AI mastering in DAW, real-time processing
- iZotope Ozone 12 — neural net-based mastering
- Apple Logic Pro 10.8 — on-device AI mastering assistant using M-series silicon

**MIDIForge DAW Plugin Concept**:
- Insert on master bus or individual tracks
- MIDI input slot: drag in the MIDI file for score-guided enhancement
- Preset modes: "Clean Up," "Warm Up," "Add Space," "Master"
- Text input for custom instructions ("bring out the bass guitar")
- Real-time preview with bypass
- Offline render for highest quality

**Technical requirements**: Must run on consumer GPU or Apple Neural Engine. Consistency models make this feasible.

### Browser Extension

Chrome/Firefox extension using Web Audio API:
- Intercept audio playback on any website (Suno, Udio, YouTube)
- Apply real-time enhancement
- All processing client-side (privacy-preserving)
- WebGPU/WebNN for neural network inference in-browser

**Audio Enhancer Pro** already demonstrates this pattern for basic audio enhancement.

### Open-Source Upscaler

Key open-source projects to build on:
- **[AudioSR](https://github.com/haoheliu/versatile_audio_super_resolution)** — diffusion-based, versatile, well-documented
- **[ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio)** — speech-focused but extensible
- **[fat_llama](https://github.com/bkraad47/fat_llama)** — FFT-based upscaling, CUDA-accelerated
- **[SonicMaster](https://github.com/AMAAI-Lab/SonicMaster)** — text-conditioned restoration and mastering

**Wildcard Idea — "MIDIForge Community Edition"**: Open-source the base enhancement model with a plugin architecture. Community contributes:
- Genre-specific enhancement profiles
- Custom degradation models for different AI music generators
- Alternative vocoder backends
- Training recipes for fine-tuning on personal data

---

## 8. What Could Go Wrong

### Information-Theoretic Ceiling

Once information is destroyed (by lossy compression, poor synthesis, or low-quality rendering), **perfect recovery is impossible**. Enhancement models can only hallucinate *plausible* replacements. For heavily degraded audio, the output is partly generated, not restored.

This means:
- Enhancement quality has a hard ceiling determined by how much information survives in the input
- The model must know when it's "making stuff up" vs. "recovering real content"
- Users may not realize some enhanced content is hallucinated

**Mitigation**: Confidence maps showing which regions are restored vs. generated. Let users decide their comfort level with hallucination.

### AI Artifacts Becoming Desirable (Lo-Fi 2.0)

Historical precedent: vinyl crackle, tape hiss, bit-crushing, lo-fi hip-hop. Every generation of technology produces artifacts that eventually become aesthetic choices.

**Risk**: If AI music artifacts become a recognizable "vibe" (the way vaporwave embraced degradation), removing them might actually reduce the music's appeal. Some listeners may *prefer* the "Suno sound."

**Mitigation**: Make enhancement optional and adjustable. Don't assume artifacts are always unwanted.

### Suno/Udio Improving Too Fast

Suno v5 (September 2025) already shows dramatic quality improvement:
- Studio-grade 44.1 kHz audio
- Distinct instrument separation
- Human-like vocal expression
- Editing tools (Warp Markers, Remove FX, Alternates)

**Risk**: By the time MIDIForge ships, the quality gap may have shrunk significantly. The target is moving fast.

**Mitigation**: Focus on use cases that remain valuable even with high-quality generation:
- **Customization**: "Make it warmer / brighter / punchier" — Suno gives you one output, MIDIForge lets you shape it
- **MIDI-specific enhancement**: Suno doesn't have access to the MIDI score; MIDIForge does
- **Style transfer**: Apply the production aesthetic of one genre/era to another
- **Consistency**: Ensure all tracks in an album have consistent mastering

### Copyright Issues

The legal landscape is actively hostile:
- **70+ copyright infringement lawsuits** against AI companies as of 2025
- **Warner Music vs. Suno settlement** (Nov 2025): Suno launching new "licensed models" in 2026
- **U.S. Copyright Office** (Jan 2025): purely AI-generated compositions cannot be copyrighted
- **TRAIN Act**: requires clear dataset attribution
- Fair use for training data remains contested (multiple cases headed to trial in 2026)

**Risk for MIDIForge**: Training on copyrighted music (even for enhancement, not generation) faces legal uncertainty. If enhancement models memorize and reproduce copyrighted musical patterns, liability is unclear.

**Mitigation**:
- Use permissively licensed music (Jamendo, Free Music Archive) like SonicMaster did
- Focus on signal-level degradation/enhancement pairs rather than musical content
- Open-source the training pipeline so users can train on their own libraries
- Synthetic degradation of creative-commons music

---

## 9. Honest Self-Critique: Which Ideas Are Actually Impractical?

### Ideas That Sound Cool But Probably Won't Work

| Idea | Why It's Tempting | Why It Probably Won't Work |
|------|------------------|---------------------------|
| **DAW session history mining** | Rich, real-world training data from professional producers | Session files require specific plugin installations to render; rarely shared publicly; massive engineering effort for limited data; legal issues |
| **YouTube tutorial before/after** | Authentic demonstrations of enhancement | Alignment is nightmare; audio quality varies wildly; copyright; the "before" may already be processed; extracting clean pairs from video audio is unreliable |
| **Multi-agent debate for mixing** | Mirrors real studio collaboration | Massive inference cost for marginal quality gain over a well-trained single model; coordination overhead; hard to evaluate "debate quality" |
| **Constitutional AI for music** | Elegant way to define quality without human labels | LLMs can't actually *hear* audio well enough yet to reliably critique it; "constitutional" principles for audio are harder to formalize than text; risks encoding specific aesthetic preferences as universal rules |
| **Browser extension with real-time neural enhancement** | Enhance any audio on any website | WebGPU/WebNN maturity is insufficient for production neural audio models in 2026; latency requirements are brutal for real-time; power consumption on laptops |
| **AlphaFold-style recycling** | Theoretically elegant iterative refinement | Standard diffusion already does iterative refinement; the "recycling" innovation from AlphaFold was specific to protein structure prediction's geometry; unclear what the analog "structure module" would be for audio |
| **Video frame interpolation for audio** | Cool cross-domain transfer | Audio already has well-established interpolation/upsampling techniques (sinc, learned); the temporal structure of audio is fundamentally different from video (phase matters enormously); existing SR models already handle this |

### Ideas That Are Underrated / Actually Practical

| Idea | Why It's Underrated |
|------|-------------------|
| **Score-guided enhancement (MIDI as prior)** | MIDIForge's unique advantage. No competitor has this. The MIDI data provides ground truth about what *should* be in the audio. This alone justifies the project. |
| **SonicMaster-style text-conditioned enhancement** | Already proven to work. The dataset construction methodology is published and reproducible. Extend it with MIDI conditioning for MIDIForge. |
| **Consistency model distillation for deployment** | AudioLCM shows 333x real-time is achievable. This makes DAW plugins and real-time API realistic, not aspirational. |
| **AI-artifact-specific degradation functions** | Low-hanging fruit. Study Suno/Udio outputs systematically, characterize their failure modes, and build degradation functions that simulate them precisely. This makes training data maximally relevant. |
| **Groove injection from legendary recordings** | AI music's sterility is a real problem. Adding micro-timing variation from human performances is technically straightforward with MIDI data and makes a disproportionate perceptual difference. |
| **Per-band enhancement** | Band-Split RNN architectures exist. Per-band processing is standard in audio engineering. Combining neural per-band processing with global coherence constraints is practical and effective. |

### The Biggest Risk Nobody Talks About

**Over-enhancement.** The history of audio processing is littered with tools that made things "better" in ways that actually destroyed musical value: the loudness war, over-compression, over-reverb removal, over-noise-reduction. MIDIForge must resist the temptation to maximize perceptual metrics at the cost of musical expression.

The best enhancement is often *subtle*. The model should learn when to do nothing.

---

## Summary: Top 5 Recommendations for MIDIForge

1. **Build on SonicMaster's foundation** — text-conditioned flow-matching enhancement, extend with MIDI score conditioning (unique differentiator)
2. **Create Suno/Udio-specific degradation functions** for training data — study their artifacts systematically
3. **Use consistency model distillation** (AudioLCM/SoundCTM) for real-time deployment in DAW plugins
4. **Implement per-frequency-band enhancement** with Band-Split RNN architecture — different artifacts need different treatment
5. **Groove injection from human performances** — the cheapest fix for AI music's most obvious flaw (sterile timing)

---

*Report compiled by Agent 6 (Wildcard Thinker), March 2026*
