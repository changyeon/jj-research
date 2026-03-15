# Agent 4: Codec Explorer — MIDIForge Research Report v2 (Revised)

**Hypothesis**: Edit learned discrete audio tokens to refine AI-generated music quality — specifically for timbre/production aspects that MIDI cannot capture.

**Scope revision**: v1 overreached by positioning codec editing as an alternative to MIDI. v2 narrows the claim: **codec editing is a complementary final stage** for timbre quality, production polish, and continuous expression — not a replacement for symbolic manipulation.

---

## Response to Devil's Advocate Critiques

### Critique: "The report argues against its own thesis"

**Conceded in part.** v1's Section 7 was stronger than Section 6 because I was honest about weaknesses but then failed to adjust the proposals accordingly. The fix: codec editing is NOT the primary MIDIForge pathway. It's a **post-rendering enhancement stage** applied after MIDI-based refinement + VSTi synthesis. This reframing resolves the contradiction — I'm not proposing to replace MIDI, I'm proposing to fix what MIDI inherently can't capture.

### Critique: "Semantic/acoustic disentanglement collapses when timbre IS content"

**Partially conceded, partially defended.**

The DA is right that violin vs. piano is semantic-level information in music. But the claim was never "swap instruments via acoustic token replacement." The actual MIDIForge use case is narrower:

- **Same instrument, better quality**: Replace acoustic tokens of a cheap-sounding synth piano with those of a Steinway recording. The semantic content (melody, rhythm) stays identical; only the sonic quality changes. [EVIDENCED — SAC demonstrates clean disentanglement for same-content quality replacement in speech; music extension is speculative]
- **Production polish**: Reverb, stereo width, dynamic range, high-frequency clarity — these are genuinely acoustic properties that don't change musical content. [EVIDENCED — sparse autoencoder research confirms loudness and spectral features are linearly separable in codec spaces]

**New evidence**: DeCodec (September 2025) achieves hierarchical disentanglement for speech-vs-background sound using orthogonal subspace projection + representation swap training. This demonstrates that mixed audio CAN be factored. Music extension requires similar work but the principle is proven. [Paper](https://arxiv.org/abs/2509.09201)

### Critique: "Audio Photoshop scaling from 750ms to musical phrases is unvalidated"

**Defended with new evidence.**

- **SimDPS** (Similarity-Guided Diffusion Posterior Sampling, submitted ICASSP 2026): Achieves **2-second gap** inpainting in piano music with perceptual plausibility. This is already 2.7x the 750ms limit DA cited. [Paper](https://arxiv.org/abs/2509.16342)
- **MAID** (Conditional Diffusion Model for Long Music Audio Inpainting): Tackles even longer gaps with conditional generation.
- Scaling from 2s to multi-bar (4-8s) is incremental, not fundamental — both token-based discrete diffusion and spectrogram-based continuous diffusion show monotonic improvement with larger training context windows. [EVIDENCED, not yet PROVEN at bar-scale]

### Critique: "Codec-to-codec translation — no paired data, kill it"

**Accepted. Killed.** The DA is right — paired cross-codec data doesn't exist and creating it is circular (you need the target codec's output, which IS the data). Removed from proposals.

### Critique: "Codec latent arithmetic — zero validation, kill it"

**Accepted. Killed.** Sparse autoencoder classification accuracy (0.75-0.87 for pitch) doesn't prove arithmetic compositionality. Removed.

### Critique: "Codec latent space as RL state — intractable, kill it"

**Partially defended, partially conceded.**

The DA is right that full RL on raw codec tokens (vocab_size x seq_length x num_layers) is intractable. But a constrained variant survives:

**Constrained Codec RL**: Instead of arbitrary token edits, restrict actions to:
1. Layer-level replacement (swap all upper RVQ layers for a segment — ~10 actions per segment)
2. Segment selection (which 1-2 second segment to edit — ~180 actions for a 3-min song)
3. Reference selection (which timbre reference to use — ~50 presets)

This gives ~90,000 action combinations — large but tractable with standard policy gradient methods. [SPECULATIVE — no direct validation but action space is now enumerable]

**Verdict**: Kill the general formulation. Keep the constrained variant as a research direction, not a near-term deliverable.

---

## Cross-Cutting Attack Responses

### Token Sequence Length

The DA's math is correct: EnCodec = 36K tokens for 3 min vs MIDI = 2-5K. But the comparison is misleading for the refined proposal:

**MIDIForge doesn't process full songs in codec space.** The workflow is:
1. MIDI-based refinement on the full song (2-5K tokens — cheap)
2. VSTi rendering (no tokens — CPU time)
3. Codec-based enhancement on **targeted segments only** (5-30 seconds each)

A 30-second segment at 75 tokens/sec (WavTokenizer) = 2,250 tokens. At 50Hz x 4 codebooks (EnCodec) = 6,000 tokens. Both are manageable. [EVIDENCED — this is standard practice in audio inpainting literature]

**New evidence for sequence compression**:
- Codec BPE: 2-5x reduction → 6,000 tokens becomes 1,200-3,000 [PROVEN](https://github.com/AbrahamSanders/codec-bpe)
- SNAC multi-scale: coarse level at 12 Hz reduces tokens proportionally [PROVEN](https://arxiv.org/abs/2410.14411)
- UniCodec single codebook: 1 codebook vs 4-9 = proportional reduction [PROVEN](https://aclanthology.org/2025.acl-long.937/)

### Music-Specific Codecs Don't Exist Yet

**Partially conceded, but the gap is closing fast.**

The DA is correct that most codecs are speech-optimized. However:
- **UniCodec** (ACL 2025): Explicitly trained on speech + music + sound. Competitive with domain-specific codecs on music metrics. Only slightly behind DAC (which has 9x more codebooks). [PROVEN](https://aclanthology.org/2025.acl-long.937/)
- **SD-Codec** (2025): Source-disentangled codec with dedicated music codebook branch. [PROVEN](https://arxiv.org/abs/2409.11228)
- **SUNAC** (November 2025): Source-aware codec that encodes individual sources from mixtures, conditioned on source type prompts. Competitive with cascade separation + conventional codec. [PROVEN](https://arxiv.org/abs/2511.16126)
- **DAC** remains strong for music at higher bitrates [PROVEN]

The trend is clear: unified and source-aware codecs are rapidly adding music support. By the time MIDIForge reaches the enhancement stage, mature music codecs will exist.

### Tractability of RL on Codec State Spaces

**Conceded for the general case.** Full RL on raw codec tokens is intractable. See the constrained variant above. For MIDIForge's near-term plan, codec RL is NOT proposed — the codec stage uses simpler approaches (inpainting, layer replacement, best-of-N selection with quality metrics).

---

## Revised Proposals (Surviving Ideas Only)

### 1. Source-Aware Codec Enhancement [EVIDENCED]

**What**: Use SD-Codec or SUNAC to encode AI-generated audio into source-disentangled codebooks, then selectively enhance per-source tokens.

**Why this survives DA critique**: Solves the "mixture problem" — the #1 weakness of codec editing. SD-Codec assigns music, speech, and SFX to separate codebook branches. SUNAC goes further, encoding individual sources from mixtures conditioned on prompts.

**For MIDIForge**: Encode the VSTi-rendered output. Get separate token streams for drums, bass, melody, etc. (analogous to Suno's stem export but in token space). Enhance each stream independently. Decode.

**Limitation**: SD-Codec disentangles by domain (speech/music/SFX), not by instrument within music. Per-instrument disentanglement is [SPECULATIVE]. SUNAC is closer (prompt-conditioned source encoding) but validated on speech mixtures, not musical ensembles.

### 2. Discrete Diffusion Inpainting for Targeted Fixes [PROVEN on music, scaling EVIDENCED]

**What**: Mask problematic segments in codec token space, re-generate via discrete diffusion conditioned on surrounding context + quality target.

**Surviving evidence**:
- Token-Based Audio Inpainting (July 2025): Works on MusicNet + MAESTRO, gaps up to 750ms [PROVEN](https://arxiv.org/abs/2507.08333)
- SimDPS (ICASSP 2026 submission): 2-second gaps in piano music [EVIDENCED](https://arxiv.org/abs/2509.16342)

**For MIDIForge**: After VSTi rendering, run quality evaluation per segment. Mask low-scoring segments. Inpaint with discrete diffusion conditioned on: (a) flanking context, (b) the original AI-generated audio as quality reference, (c) text description.

### 3. RVQ Layer Replacement for Timbre Enhancement [EVIDENCED]

**What**: Keep lower RVQ layers (structure/content) from VSTi output. Replace upper RVQ layers (timbre/detail) with tokens derived from high-quality reference audio.

**Surviving evidence**:
- MaskGCT (ICLR 2025): RVQ dropout training proves models reconstruct coherently from partial layers [PROVEN]
- SpeechTokenizer/DualCodec: RVQ-1 = semantic, RVQ-2+ = acoustic is architecturally established [PROVEN]
- Factorized RVQ-GAN (Interspeech 2025): True disentanglement across linguistic levels [PROVEN for speech]

**For MIDIForge**: Encode VSTi output → keep layers 1-2 (preserves notes, rhythm). Generate or copy layers 3+ from a high-quality reference recording of the same instrument. Decode. Result: same notes, better timbre.

**Honest limitation**: Works cleanly for single instruments. Multi-instrument mixtures may have cross-layer entanglement that breaks this. [SPECULATIVE for multi-instrument use]

### 4. MIDI-Conditioned Codec Generation (Hybrid) [PROVEN for piano]

**What**: Use MIDI as structural conditioning, generate codec tokens directly (bypassing VSTi entirely for final render).

**Surviving evidence**:
- MIDI-VALLE (ISMIR 2025): MIDI + 3-second audio prompt → full frequency-accurate synthesis with realistic timbre. Proven for piano. [PROVEN](https://arxiv.org/abs/2507.08530)
- Controllable Music Loops (ACM MM 2024): Multi-stage cross-attention MIDI→audio with instrument-aware RL [PROVEN](https://dl.acm.org/doi/10.1145/3664647.3681187)

**For MIDIForge**: After MIDI refinement (Agents 1-2), skip VSTi entirely for supported instruments. Feed refined MIDI + timbre reference audio → MIDI-VALLE-style model → codec tokens → audio.

**Why this is the strongest codec direction**: Eliminates the VSTi rendering bottleneck AND the codec information loss from encode-decode cycles. You only decode once. The MIDI provides exactly the structural control that codecs lack natively.

**Honest limitation**: Only proven for piano. Multi-instrument generalization is [SPECULATIVE].

### 5. Progressive Quality Enhancement [EVIDENCED]

**What**: Generate coarse codec tokens first (layer 1 only), then iteratively add detail layers with quality guidance.

**Evidence**: MaskGCT's RVQ dropout + MusicGen's codebook delay pattern both demonstrate coarse-to-fine generation as architecturally natural. [PROVEN for generation, SPECULATIVE for iterative refinement]

---

## Killed Ideas (Accepted)

| Idea | DA Verdict | My Response |
|------|-----------|-------------|
| Codec-to-codec translation | FANTASY | **Killed.** No paired data path. |
| Codec latent arithmetic | FANTASY | **Killed.** Classification =/= compositionality. |
| Codec RL (general form) | FANTASY | **Killed as general approach.** Constrained variant survives as research direction only. |
| Audio Photoshop (full vision) | MAYBE | **Downscoped.** Segment-level inpainting survives. Full "Photoshop" is [ASPIRATIONAL]. |

---

## RISK REGISTER

### Risk 1: Music Codec Quality Ceiling
**Risk**: No existing codec reconstructs music at studio quality. Even DAC (the best for music) has perceptual artifacts. Each encode-decode cycle degrades quality.
**Probability**: HIGH (this is a measured fact, not a risk — it's a current limitation)
**Impact**: The codec enhancement stage makes audio WORSE, not better.
**Mitigation**:
- Use codec editing ONLY on segments where the input quality is already below the codec's reconstruction ceiling (i.e., the codec can only help, not hurt)
- Prefer the MIDI-conditioned codec generation path (Proposal 4) which decodes only once — no encode-decode cycle
- Gate the enhancement: compare codec-edited output vs. original; keep whichever scores higher on quality metrics
- **Concrete test**: Encode 100 Suno songs through DAC/EnCodec/UniCodec, decode, measure quality delta. If round-trip degrades quality for >50% of samples, codec editing is not viable as default.

### Risk 2: Disentanglement Doesn't Transfer to Music
**Risk**: All semantic-acoustic disentanglement is validated on speech. Music has fundamentally different statistics (polyphony, harmonic complexity, instrument mixing). Disentanglement may not work.
**Probability**: MEDIUM-HIGH
**Impact**: "Keep content, replace quality" fails — replacing acoustic tokens also changes musical content.
**Mitigation**:
- Start with single-instrument music (piano, guitar) where speech-like disentanglement is most likely to transfer
- Use SD-Codec / SUNAC which already have music-specific codebook branches
- **Concrete test**: Encode piano music with SAC/DualCodec. Replace acoustic tokens with those from a different recording of the same piece. Measure content preservation (melody/rhythm accuracy) vs. quality change. If content degrades >10%, disentanglement doesn't work for music.

### Risk 3: Segment-Level Editing Creates Boundary Artifacts
**Risk**: Editing codec tokens for a 2-second segment creates audible discontinuities at edit boundaries when decoded.
**Probability**: MEDIUM
**Impact**: Enhanced segments sound fine in isolation but jarring in context.
**Mitigation**:
- Use derivative-based regularization at boundaries (proven in Token-Based Audio Inpainting paper)
- Overlap-add: edit overlapping segments, crossfade in decoded audio
- SimDPS approach: use similarity-guided context matching to ensure coherence
- **Concrete test**: Inpaint 50 random 2-second segments in music. Measure boundary artifacts via spectral discontinuity metric. If >30% have audible artifacts, increase overlap or switch to full-segment re-generation.

---

## MINIMUM VIABLE EXPERIMENT

**Goal**: Demonstrate that selective codec token replacement improves audio quality on AI-generated music.

### Setup
- **Codec**: EnCodec (4 codebooks, 50 Hz, 24 kHz) — most mature, good music support
- **Alternative**: UniCodec (single codebook) — compare compression vs quality
- **Data**: 20 Suno-generated songs (diverse genres: pop, rock, electronic, orchestral, jazz)
- **Reference**: 20 corresponding high-quality recordings from Freesound/FMA (matched by genre/instrumentation, not content)
- **Tools**:
  - `encodec` Python package ([github.com/facebookresearch/encodec](https://github.com/facebookresearch/encodec))
  - `unicodec` ([github.com/Jiang-Yidi/UniCodec](https://github.com/Jiang-Yidi/UniCodec))
  - FAD computation: `frechet_audio_distance` package
  - CLAP score: `laion-clap` package
  - VISQOL for perceptual quality

### Experiment 1: Round-Trip Quality (1 day)
**Question**: Does encode-decode degrade Suno audio?
1. Encode 20 Suno songs through EnCodec at 6kbps and 24kbps
2. Decode back to audio
3. Measure: VISQOL(original, round-tripped), spectral distance, informal listening
4. **Success**: VISQOL > 4.0 at 24kbps (minimal degradation)
5. **Kill signal**: VISQOL < 3.5 at 24kbps → codec editing is not viable (the bottleneck is too lossy)

### Experiment 2: Layer Replacement (3 days)
**Question**: Can replacing upper RVQ layers improve perceived quality?
1. Encode 20 Suno songs with EnCodec (4 codebooks)
2. Encode 20 reference recordings (same genre) with EnCodec
3. For each Suno song:
   a. Keep codebooks 1-2 (structure) from Suno encoding
   b. Replace codebooks 3-4 (detail) with corresponding tokens from genre-matched reference
   c. Decode the hybrid token sequence
4. Measure:
   - Content preservation: melody extraction (CREPE) on original vs. hybrid → correlation > 0.9
   - Quality change: VISQOL(Suno original) vs VISQOL(hybrid) — want hybrid >= original
   - Subjective: A/B listening test with 5 people, 10 pairs each
5. **Success**: Hybrid scores >= original on VISQOL for >50% of songs AND melody correlation > 0.85
6. **Kill signal**: Hybrid consistently worse AND melody is corrupted

### Experiment 3: Targeted Inpainting (5 days)
**Question**: Can we improve the worst segments of a song via token inpainting?
1. For each Suno song, compute per-segment (2-second) quality scores (VISQOL, spectral flatness)
2. Identify the 3 lowest-scoring segments per song
3. Mask those segments in token space
4. Re-generate using:
   a. Simple: copy tokens from nearest high-scoring segment of same song (baseline)
   b. Advanced: train a small masked token prediction model on the 20 songs (if time permits)
5. Decode and compare segment quality
6. **Success**: Inpainted segments score >= original segments on VISQOL for >60% of cases
7. **Kill signal**: Inpainting consistently produces worse or incoherent results

### Timeline: 2 weeks total
- Days 1-2: Setup, data collection, Experiment 1
- Days 3-5: Experiment 2 (layer replacement)
- Days 6-10: Experiment 3 (inpainting) + analysis + report

### Hardware
- 1x GPU (A100 or equivalent) for codec encoding/decoding and any model training
- Total compute: ~50 GPU-hours (encoding/decoding is fast; model training for Exp 3 is the bottleneck)
- **Cost**: ~$100-200 at cloud GPU rates

### Decision Matrix

| Experiment | Result | Next Step |
|-----------|--------|-----------|
| Exp 1 fails (round-trip too lossy) | VISQOL < 3.5 | Kill codec editing entirely for MIDIForge |
| Exp 1 passes, Exp 2 fails | Layer replacement hurts quality | Abandon layer surgery, focus on inpainting only |
| Exp 1+2 pass, Exp 3 fails | Inpainting doesn't help | Use layer replacement only, not targeted editing |
| All pass | All success criteria met | Proceed to scaled experiments with MIDI-conditioned generation |

---

## Revised References

### Core (Directly Validated on Music)
- [Token-Based Audio Inpainting via Discrete Diffusion (2025)](https://arxiv.org/abs/2507.08333) — PROVEN on MusicNet/MAESTRO
- [SimDPS: Long-Gap Music Inpainting (ICASSP 2026)](https://arxiv.org/abs/2509.16342) — EVIDENCED, 2s gaps
- [MIDI-VALLE (ISMIR 2025)](https://arxiv.org/abs/2507.08530) — PROVEN for piano
- [UniCodec (ACL 2025)](https://aclanthology.org/2025.acl-long.937/) — PROVEN unified codec for music
- [EnCodec](https://github.com/facebookresearch/encodec) — PROVEN, mature
- [DAC](https://github.com/descriptinc/descript-audio-codec) — PROVEN, best music perceptual quality
- [AudioCodecBench (2025)](https://arxiv.org/abs/2509.02349) — PROVEN benchmark

### Source-Aware Codecs (Key for MIDIForge)
- [SD-Codec (2025)](https://arxiv.org/abs/2409.11228) — PROVEN source disentanglement
- [SUNAC (November 2025)](https://arxiv.org/abs/2511.16126) — PROVEN prompt-conditioned source encoding
- [DeCodec (September 2025)](https://arxiv.org/abs/2509.09201) — PROVEN orthogonal subspace disentanglement

### Disentanglement (Speech-Validated, Music-Speculative)
- [SAC (2025)](https://arxiv.org/abs/2510.16841) — PROVEN clean disentanglement (speech)
- [DualCodec (Interspeech 2025)](https://arxiv.org/abs/2505.13000) — PROVEN dual-stream
- [DSA-Tokenizer (2026)](https://arxiv.org/abs/2601.09239) — PROVEN flow-based fusion
- [Factorized RVQ-GAN (Interspeech 2025)](https://arxiv.org/abs/2506.15456) — PROVEN hierarchical factorization

### Interpretability & Analysis
- [Sparse Autoencoders for Audio Latent Spaces (2025)](https://arxiv.org/abs/2510.23802) — PROVEN interpretable features
- [Discrete Audio Tokens Survey (2025)](https://arxiv.org/abs/2506.10274) — Comprehensive reference

### Generation & Editing
- [MusicGen / AudioCraft](https://github.com/facebookresearch/audiocraft) — PROVEN
- [MaskGCT (ICLR 2025)](https://proceedings.iclr.cc/paper_files/paper/2025/file/74a31a3b862eb7f01defbbed8e5f0c69-Paper-Conference.pdf) — PROVEN RVQ dropout
- [AUDIT](https://arxiv.org/abs/2304.00830) — PROVEN instruction-guided editing
- [Arrange, Inpaint, and Refine (IJCAI 2024)](https://www.ijcai.org/proceedings/2024/0851.pdf) — PROVEN
- [Controllable Music Loops (ACM MM 2024)](https://dl.acm.org/doi/10.1145/3664647.3681187) — PROVEN

### Sequence Compression
- [Codec BPE](https://github.com/AbrahamSanders/codec-bpe) — PROVEN 2-5x reduction
- [SNAC](https://arxiv.org/abs/2410.14411) — PROVEN multi-scale
- [WavTokenizer (ICLR 2025)](https://github.com/jishengpeng/WavTokenizer) — PROVEN extreme compression (but poor on music)
