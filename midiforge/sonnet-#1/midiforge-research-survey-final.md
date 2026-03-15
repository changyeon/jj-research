# MIDIForge: Final Research Survey

**Date:** 2026-03-16
**Status:** Post-debate synthesis. Two rounds of Devil's Advocate scrutiny applied.

---

## 1. Executive Summary

**The Core Idea:** MIDIForge aims to bridge the quality gap between AI-generated music (Suno, Udio) and professional studio recordings by transcribing AI audio to MIDI, re-rendering through high-quality VSTi synthesizers, and applying RL-driven refinement and audio enhancement techniques.

**DA Round 2 Confidence Rating: 5/10 — CONDITIONAL GO.** The project can produce meaningful results if scoped narrowly to electronic genres and validated through minimum viable experiments in the first 2 weeks. Three conditions must be met: (1) transcription F1 > 50% on AI audio, (2) at least one reward metric achieves tau > 0.3 with human judgments on AI music, and (3) DawDreamer renders at > 5x realtime for at least one VSTi.

**Top 3 Approaches That Survived Scrutiny:**
1. **AI-artifact-specific degradation functions + SonicMaster-style enhancement** — independently valuable, no pipeline dependencies, publishable contribution
2. **DPO with MAD reward for MIDI refinement** — avoids rendering bottleneck, best available metric (tau=0.62), staged risk via kill criteria
3. **Preset retrieval via CLAP embeddings** — zero training required, builds reusable asset, simple engineering

---

## 2. Ideas That Survived Scrutiny

### 2.1 AI-Artifact-Specific Degradation Functions + SonicMaster Enhancement

**What it is:** Systematically characterize artifacts in Suno/Udio output (synthetic sheen, thin highs, squashed dynamics, spectral smoothing), create DSP functions that simulate them, apply to studio recordings to generate paired training data, and fine-tune a text-conditioned flow-matching enhancement model (SonicMaster architecture).

**Evidence level:** [EVIDENCED] — SonicMaster proven for generic degradation; AI-specific degradation functions are novel but technically straightforward DSP operations. Suno artifact types are documented in community guides.

**DA's strongest attack:** "No one has published a systematic study of AI music artifact types, let alone created simulation functions." And: "Suno v5 artifacts may differ from v4, and v6 may have entirely new artifacts."

**Why it survived:** It's independently valuable regardless of the full pipeline. It produces a publishable dataset. It doesn't require MIDI transcription, RL, or VSTi to work. SonicMaster already proves the enhancement architecture works; this extends it with domain-relevant training data. Artifact drift across Suno versions is manageable with periodic re-characterization.

**Minimum viable experiment:** 1 person, 1 week, ~$50. Generate 100 Suno tracks + 100 genre-matched studio recordings. Measure spectral differences. Implement 3-5 degradation functions. A/B test synthetic vs. real degradation (pass = listeners at chance). Fine-tune small enhancement model on 50 pairs, test on real Suno audio.

---

### 2.2 Fine-Tune Transcription (YourMT3+) on AI-Generated Audio

**What it is:** Use adversarial domain adaptation (Kwon et al., 2024) to adapt YourMT3+ from clean/synthetic audio to AI-generated audio domain, optionally supplemented by fine-tuning on Suno's own MIDI exports as noisy labels.

**Evidence level:** [EVIDENCED] — YourMT3+ achieves 74.84% Multi F1 on Slakh [PROVEN]. Kwon et al. annotation-free approach achieves F1 0.57-0.77 with zero real labels [PROVEN]. Domain adaptation for AMT published at ICASSP 2025 [PROVEN]. Applicability to AI-generated audio is [SPECULATIVE].

**DA's strongest attack:** "There is zero evidence that fine-tuning YourMT3+ on noisy Suno MIDI labels will improve performance on AI-generated audio. The annotation-free approach achieved only 57% F1 on Slakh mixtures. If Suno's MIDI export is garbage, the entire pipeline collapses."

**Why it survived:** The adversarial domain adaptation path requires no labeled AI-audio data — only unlabeled Suno audio and synthetic VSTi renders. All components exist. The noisy-label path (Idea A) is gated on a hard criterion: Suno MIDI F1 > 70% or kill. Both ideas are cheap to test ($30-130, 2 weeks).

**Minimum viable experiment:** 1 person, 1 week. Take 20 Suno songs across genres. Run zero-shot YourMT3+ (with and without Demucs separation). Render MIDI through VSTi. A/B test against Suno original with 10 listeners. GO/NO-GO: VSTi preferred > 30% for any genre.

---

### 2.3 DPO with MAD Reward for MIDI Refinement

**What it is:** Use Direct Preference Optimization (offline RL) to improve MIDI quality. Generate N completions from base model, score with MAD metric + rule-based penalties, construct preference pairs, run 3 DPO iterations. Graduate to online GRPO only if DPO validates.

**Evidence level:** [EVIDENCED] — NotaGen proved DPO works for symbolic music quality (3 CLaMP-DPO rounds sufficient) [PROVEN]. MAD achieves tau=0.62 with human preferences [PROVEN]. SMART proved GRPO improves human ratings for piano MIDI [PROVEN]. Multi-instrument and AI-audio domains are [SPECULATIVE].

**DA's strongest attack:** "DPO has a low ceiling. NotaGen showed 3 DPO rounds sufficient for musicality in ABC notation, not for production quality in audio. The gap between 'slightly better MIDI' and 'studio-quality audio' may be too large for DPO to bridge."

**Why it survived:** DPO avoids the VSTi rendering bottleneck entirely (offline, one-time batch render). It's cheap (~$55, 1 week). The kill criterion is clear: if DPO-improved MIDI isn't preferred > 55% by humans, the reward signal is insufficient. It's properly staged — only proceed to expensive GRPO after validation.

**Minimum viable experiment:** 1 person, 1 week, < $55. Pre-trained piano Transformer + MAA Content Enjoyment reward + TinySoundfont rendering. Generate 5K clips, construct 2.5K preference pairs, 3 DPO rounds. A/B test with 10 listeners (200 comparisons). Success: > 60% win rate.

---

### 2.4 Preset Retrieval via CLAP Embeddings

**What it is:** Build an indexed library of VSTi presets (Surge XT 2800+, Dexed 1024, Vital community). Render a standard MIDI phrase through each preset via DawDreamer. Compute CLAP embeddings. At inference, retrieve top-K presets by CLAP similarity to text description or reference audio.

**Evidence level:** [EVIDENCED] — CLAP retrieval is established. DawDreamer rendering is [PROVEN]. Preset enumeration is engineering, not research.

**DA's strongest attack:** "CLAP was trained on audio-text alignment, not timbral similarity. Two presets with identical text descriptions can sound very different."

**Why it survived:** No training required. No differentiable-to-real transfer gap. Builds a useful asset regardless of whether the full pipeline works. Even if CLAP similarity is imperfect, it narrows the search space from thousands to a manageable handful. CMA-ES fine-tuning can then optimize from the retrieved starting point.

**Minimum viable experiment:** 2 days. Render 100 Surge XT presets through DawDreamer. Compute CLAP embeddings. Test retrieval with 10 text queries. Subjective validation: do retrieved presets match descriptions?

---

### 2.5 Hybrid Rendering (Keep Suno Vocals/Acoustic, Re-render Synths)

**What it is:** Use Demucs to separate AI audio into stems. Keep vocal and acoustic instrument stems from the original. Only transcribe and re-render synthetic/electronic stems through VSTi.

**Evidence level:** [EVIDENCED] — Demucs 6-stem separation achieves SDR 9.20 dB on MUSDB HQ [PROVEN]. Concept is novel combination of proven components.

**DA's strongest attack:** "Adds pipeline complexity. Now you need Demucs separation to be perfect for the stems you keep AND transcription to be good for the stems you re-render. Two things that can go wrong instead of one."

**Why it survived:** Elegantly sidesteps the hardest problems (vocal transcription, acoustic instrument realism where free VSTi are weak). Scopes MIDIForge to where it can actually win. Honest about limitations.

**Minimum viable experiment:** Included in Agent 1's main MVE. Compare full re-render vs. hybrid (keep vocals) on 5 pop songs with listeners.

---

### 2.6 Hard Gates in Reward Stack

**What it is:** Split RL reward into hard gates (binary veto: artifact detection, diversity floor) and soft rewards (optimizable: SongEval musicality, Human-CLAP, MAA-PQ, KL penalty). Hard gates cannot be gamed by RL.

**Evidence level:** [EVIDENCED] — GAPT (ICLR 2026) proved complementary constraints prevent reward hacking [PROVEN]. SMART demonstrated Goodhart's Law in music RL [PROVEN]. Hard gate architecture is standard in constrained optimization.

**DA's strongest attack:** "The soft rewards still have unknown correlation on AI-generated music."

**Why it survived:** The architectural insight is sound: you can't game a hard gate. Artifacts detected = -1.0 regardless. This prevents the worst failure modes while letting RL optimize nuances through soft rewards. The MVE validates whether soft rewards correlate before any RL training begins.

**Minimum viable experiment:** Part of Agent 5's MVE (2 weeks, ~$500). Measure tau between each metric and human judgments on 50 AI-generated clips.

---

## 3. Ideas That Were Killed (and Why)

### Killed in DA Round 1

| Idea | Source | Kill Reason |
|------|--------|-------------|
| Use AI generator internal representations | Agent 1 | Suno/Udio are closed-source. Will never provide access to intermediate representations. |
| Self-play adversarial quality competition | Agent 2 | Noisy reward judges (tau=0.14-0.62) cause convergence to adversarial exploits, not better music. |
| Constitutional AI for music quality | Agent 2 | LLMs achieve ~50% agreement with humans on audio quality. Too unreliable. |
| Cross-domain transfer from image/robotics RL | Agent 2 | Piano rolls have 2D structure but music has temporal semantics images lack. |
| 3-level hierarchical multi-agent RL | Agent 2 | Infeasible for 3-5 people in 6 months. No working system at this scale for music. |
| Universal instrument adapter | Agent 3 | Meta-learning across FM/wavetable/subtractive/sampler is an unsolved ML problem. |
| Ensemble rendering with auto-orchestration | Agent 3 | Automatic orchestration is itself an unsolved PhD-level problem. |
| Multi-resolution editing (4 codec levels) | Agent 4 | Cross-resolution consistency is unsolved. 5-year thesis, not 6-month project. |
| Codec token interpolation | Agent 4 | Discrete token spaces don't interpolate well. |
| Adversarial token refinement | Agent 4 | Straight-through estimators have known gradient bias in practice. |
| Physiological signals (EEG/GSR) as ground truth | Agent 5 | Equipment cost, individual variation, emotion != quality. |
| AlphaFold-style recycling for audio | Agent 6 | Standard diffusion already does iterative refinement. No novel analog. |
| Multi-agent debate for mixing | Agent 6 | Massive inference cost for marginal gain. |
| ControlNet for Audio | Agent 6 | Building it is a full research project, not an enhancement trick. |

### Killed/Demoted in DA Round 2

| Idea | Source | Kill Reason |
|------|--------|-------------|
| Score-guided enhancement (MIDI as prior) | Agent 6 | Wrong MIDI is worse than no MIDI. Demoted to optional add-on when F1 > 70%. |
| Groove injection from recordings | Agent 6 | "Technically straightforward" was unsubstantiated. Research-stage, not deployable. |
| Selective inpainting for artifact removal | Agent 6 | Requires both reliable artifact detector AND high-quality inpainter. Two research problems. |
| Full codec-based approach as primary track | Agent 4 | Demoted to focused experiment. Music-specific semantic-acoustic codec doesn't exist. |
| VSTi parameter optimization via online RL | Agent 2+3 | Rendering bottleneck makes this computationally infeasible for full songs. Use preset retrieval + CMA-ES instead. |
| Neural VSTi Emulator | Agent 3 | 139 hours CPU time per synth for data gen. Deferred to Phase 2+ if basic pipeline validates. |
| Instrument-specific editing in token space | Agent 4 | Source separation in token space is undemonstrated. Retracted. |

---

## 4. The Honest Research Roadmap

### Phase 1: MVE Gates (Weeks 1-2)

**Objective:** Validate or invalidate the core hypothesis before building anything.

**Three parallel MVEs (1 person each, 1-2 weeks):**

| MVE | Owner | Cost | Key Question |
|-----|-------|------|-------------|
| Transcribe-Render-Compare | Agent 1 | $30-130 | Does AI audio -> MIDI -> VSTi produce audio preferred over original? |
| Reward Correlation Test | Agent 5 | ~$500 | Do automated metrics correlate (tau > 0.3) with human quality judgments on AI music? |
| DawDreamer Rendering Benchmark | Agent 3 | $0 | Does VSTi render at > 5x realtime headlessly? |

**GO/NO-GO GATE:**
- ALL three conditions must pass for full pipeline approach
- If Condition 1 fails: Pivot to pure audio enhancement (SonicMaster fork) — abandon MIDI path
- If Condition 2 fails: Abandon RL entirely. Focus on supervised enhancement.
- If Condition 3 fails: Drop RL with VSTi. Use soundfont-only RL or DPO-only.

**MINIMUM VIABLE DELIVERABLE:** Honest F1 numbers for transcription on AI audio. Reward-human correlation measurements. Rendering speed benchmarks. GO/NO-GO decision with data.

**RISK MITIGATION / FALLBACK:** If all three conditions fail, the project pivots entirely to Agent 6's approach: fork SonicMaster, train on AI-artifact-specific degradation data, ship text-conditioned enhancement without MIDI. This fallback is viable regardless of MVE outcomes.

---

### Phase 2: Core Implementation (Weeks 3-10)

**Contingent on Phase 1 passing. Two parallel tracks:**

**Track A: Enhancement (Independent — proceeds regardless)**
- Weeks 3-4: AI-artifact characterization study (100 Suno + 100 studio, 3 audio engineers)
- Weeks 5-6: Implement degradation functions, create 25K paired training set
- Weeks 7-8: Fork SonicMaster, retrain on AI-artifact-specific data
- Weeks 9-10: Add optional MIDI conditioning branch (if transcription F1 > 70%)

**Track B: MIDI Pipeline (Contingent on Phase 1 gates)**
- Weeks 3-4: Implement adversarial domain adaptation for YourMT3+ on AI audio
- Weeks 5-6: Fine-tune on Suno MIDI exports (if Suno MIDI F1 > 70%)
- Weeks 7-8: Build preset retrieval library (CLAP-indexed, 4000+ presets)
- Weeks 9-10: DPO with MAD reward for MIDI refinement (3 rounds)

**GO/NO-GO GATE:**
- Track A: Enhancement model improves at least 1 objective metric (PESQ, ViSQOL) on real Suno audio AND is preferred by > 55% of listeners vs. unprocessed Suno
- Track B: Domain-adapted transcription achieves F1 > 65% on AI audio AND DPO-improved MIDI preferred > 55% by listeners

**MINIMUM VIABLE DELIVERABLE:**
- Track A: A text-conditioned enhancement model fine-tuned for AI music artifacts
- Track B: An AI-audio-adapted transcription pipeline + CLAP-indexed preset library + DPO-improved MIDI

**RISK MITIGATION / FALLBACK:**
- If Track B fails, all resources redirect to Track A (enhancement-only)
- If Track A fails (AI artifacts not characterizable), pivot to generic SonicMaster with larger Jamendo training set

---

### Phase 3: Evaluation with Pre-Registered Criteria (Weeks 11-14)

**Pre-registered success criteria (defined before experiments run):**

| Metric | Threshold | Tool |
|--------|-----------|------|
| Human pairwise preference vs. Suno original (electronic genres) | > 55% | Prolific, 30 participants, 500 comparisons |
| Human pairwise preference vs. Suno original (all genres) | > 40% | Same |
| MAD score vs. professional reference corpus | Lower than Suno original | MAD toolkit |
| FAD (CLAP-LAION) vs. professional reference | Lower than Suno original | frechet-audio-distance |
| CMI-RewardBench evaluation | Competitive with baselines | CMI-RM toolkit |

**GO/NO-GO GATE:** If enhanced/re-rendered audio is not preferred over Suno original in > 40% of comparisons across all genres, the project thesis is invalidated for the general case. Scope to specific genres where it wins.

**MINIMUM VIABLE DELIVERABLE:** Published benchmark results. Open-source enhancement model. AI-artifact degradation dataset.

**RISK MITIGATION / FALLBACK:** Even if the full pipeline fails, the artifact characterization dataset and enhancement model trained on it are independently publishable contributions.

---

## 5. Risk Register

| # | Risk | Severity | Likelihood | Mitigation |
|---|------|----------|------------|------------|
| 1 | **Transcription F1 on AI audio too low for usable MIDI** | CRITICAL | MEDIUM-HIGH | MVE Week 1. If F1 < 50%, abandon MIDI path. Pivot to enhancement-only. |
| 2 | **Reward signal near-random on AI-generated music** (all per-sample metrics tau < 0.3) | CRITICAL | MEDIUM | MVE Week 2 (Agent 5). If fails, abandon online RL. Fall back to DPO with human preference data or supervised enhancement. |
| 3 | **Suno/Udio improve faster than MIDIForge can add value** (Suno v6 closes quality gap) | HIGH | HIGH | Focus on customization (style transfer, text-conditioned mixing) not just quality uplift. Ensure enhancement model works standalone. |
| 4 | **VSTi rendering sounds worse than Suno for most genres** (free VSTi quality ceiling) | HIGH | MEDIUM-HIGH | Scope v1 to electronic genres. Hybrid rendering: keep Suno vocals/acoustic. Budget $200-500 for one commercial library to test. |
| 5 | **Suno MIDI export quality insufficient for fine-tuning** (F1 < 60%) | HIGH | MEDIUM | Gate on F1 > 70%. If below, rely solely on adversarial domain adaptation (no labeled data needed). |
| 6 | **VSTi rendering too slow for RL loop** (< 5x realtime) | HIGH | MEDIUM | Soundfont for RL, VSTi at inference only. DPO (offline) as primary. Pre-render fixed library. |
| 7 | **Multi-signal reward causes unstable RL training** | MEDIUM | MEDIUM | Start with single reward (SongEval musicality). Add signals incrementally. Hard gates prevent catastrophic failures. |
| 8 | **AI-artifact degradation functions don't match real AI artifacts** | MEDIUM | MEDIUM | Validate in MVE: A/B test synthetic vs. real. If mismatch > 30%, iterate on functions. Include real AI audio in validation set. |
| 9 | **DPO ceiling too low for production quality improvement** | MEDIUM | MEDIUM | DPO is cheap to test. If < 55% human preference, graduate to GRPO. If GRPO also fails, reward signal is the problem. |
| 10 | **CLAP embeddings don't capture timbral similarity for preset retrieval** | LOW-MEDIUM | MEDIUM | Validate with 10 text queries. If poor, switch to instrument classifier + spectral features for retrieval. |

---

## 6. The Day 1 Experiment

### The "Transcribe-Render-Compare" Test

This is the single most important experiment. It costs ~$130 and 1 week. It answers the existential question: **does AI audio -> MIDI -> VSTi produce audio that humans consider comparable to or better than the original?**

#### Exact Tools

| Tool | Version | Source | Purpose |
|------|---------|--------|---------|
| YourMT3+ | Latest | [github.com/mimbres/YourMT3](https://github.com/mimbres/YourMT3) | Multi-instrument transcription |
| HT-Demucs | v4 htdemucs_6s | [github.com/facebookresearch/demucs](https://github.com/facebookresearch/demucs) | 6-stem source separation |
| DawDreamer | 0.8.4 | `pip install dawdreamer` | Headless VSTi rendering |
| Surge XT | Latest VST3 | [surge-synthesizer.github.io](https://surge-synthesizer.github.io/) | Synth rendering |
| Dexed | Latest VST3 | [asb2m10.github.io/dexed](https://asb2m10.github.io/dexed/) | FM synth rendering |
| sfizz + VSCO 2 CE | Latest | [sfz.tools/sfizz](https://sfz.tools/sfizz/) + [versilian-studios.com/vsco-community](https://versilian-studios.com/vsco-community/) | Acoustic/orchestral rendering |
| Basic Pitch | Latest | [github.com/spotify/basic-pitch](https://github.com/spotify/basic-pitch) | Pitch bend extraction (fallback) |
| FluidSynth | Latest | System package | GM soundfont baseline |
| Suno Studio | Premier ($30/mo) | [suno.com](https://suno.com) | Generate test songs + export MIDI |

#### Exact Data

- 20 Suno-generated songs: 5 electronic (EDM, synthpop, ambient), 5 pop, 5 hip-hop, 5 rock
- Export: full mix audio (MP3) + MIDI export (where available) from Suno Studio

#### Exact Steps

**Day 1: Setup + Data Collection + Rendering Benchmark**
1. Install all tools. Verify Surge XT, Dexed, sfizz render headlessly via DawDreamer.
2. Benchmark rendering speed: render 10s, 30s, 3min MIDI clips through each VSTi. Record wallclock/audio seconds.
3. Generate 20 Suno songs. Download audio + MIDI exports.

**Day 2: Transcription**
1. Run HT-Demucs 6-stem separation on all 20 songs.
2. Run YourMT3+ on each separated stem (vocals, drums, bass, guitar, piano, other).
3. Run YourMT3+ on full mix (no separation) for comparison.
4. Merge per-stem MIDI into multi-track MIDI files.
5. Compute note onset F1 between YourMT3+ output and Suno MIDI exports.

**Day 3: Rendering**
1. Map each MIDI track to a VSTi: drums -> sfizz drum kit, synths -> Surge XT, bass -> Dexed, strings -> sfizz+VSCO2.
2. Render all tracks through DawDreamer, mix to stereo.
3. Also render through GM soundfont (FluidSynth) as baseline.
4. Apply basic mastering via Pedalboard: reverb, gentle EQ, compression, limiter to -14 LUFS.
5. Normalize all versions to same loudness.

**Day 4-5: Human Evaluation**
1. Prepare blind A/B pairs: (Original Suno, VSTi render) for each song.
2. Recruit 10 listeners.
3. For each of 20 songs, each listener answers:
   - "Which sounds more like a professional studio recording?" (forced choice)
   - "How musically similar are A and B?" (1-5 scale)
4. Total: 200 forced-choice comparisons.

**Day 6-7: Analysis**
1. Compute preference rates by genre.
2. Compute inter-rater agreement (Fleiss' kappa).
3. Identify failure modes: which genres, which instruments fail worst.
4. Write up results and GO/NO-GO recommendation.

#### Expected Outcome

Based on the evidence reviewed, honest expectations:
- **Electronic genres:** VSTi render may be preferred 35-50% (synths are the strength of free VSTi)
- **Pop/rock:** VSTi render likely preferred 20-35% (vocals and guitars will suffer)
- **Overall F1 (zero-shot):** Likely 50-70% (dense AI mixes will be harder than Slakh)

#### Success/Failure Criteria

| Metric | STOP | PROCEED (cautiously) | PROCEED (confidently) |
|--------|------|---------------------|----------------------|
| VSTi preferred over Suno (any genre) | < 25% in ALL genres | 25-45% in at least 1 genre | > 45% in at least 1 genre |
| Musical similarity (mean) | < 2.0 | 2.0-3.0 | > 3.0 |
| Zero-shot note onset F1 | < 40% | 40-65% | > 65% |

**STOP = abandon MIDI path, pivot to enhancement-only.**

---

## 7. Prioritized Reading List

Papers that directly inform implementation decisions, ordered by criticality:

| # | Paper | Why It Matters | Venue |
|---|-------|----------------|-------|
| 1 | [YourMT3+](https://arxiv.org/abs/2407.04822) (Chang et al., 2024) | SOTA multi-instrument transcription — our primary transcription model | IEEE MLSP 2024 |
| 2 | [SonicMaster](https://arxiv.org/abs/2508.03448) (Melechovsky et al., 2025) | Text-conditioned flow-matching enhancement — our primary enhancement architecture | arXiv 2025 |
| 3 | [SMART](https://arxiv.org/abs/2504.16839) (Jonason et al., 2025) | GRPO for symbolic music + Goodhart demonstration — defines RL approach and pitfalls | AES 2025 |
| 4 | [MAD & MusicPrefs](https://arxiv.org/abs/2503.16669) (Huang et al., 2025) | Best evaluation metric (tau=0.62) — defines our checkpoint selection metric | arXiv 2025 |
| 5 | [Annotation-free AMT](https://arxiv.org/abs/2312.10402) (Kwon et al., 2024) | Adversarial domain adaptation without labels — our primary domain adaptation strategy | ICASSP 2025 |
| 6 | [GAPT](https://arxiv.org/abs/2511.17879) (ICLR 2026) | Adversarial post-training prevents reward hacking — diversity preservation approach | ICLR 2026 |
| 7 | [SongEval](https://arxiv.org/abs/2505.10793) (2025) | 5-dimensional music quality scoring — our primary RL reward source | arXiv 2025 |
| 8 | [MR-FlowDPO](https://arxiv.org/abs/2512.10264) (2025) | Multi-reward DPO proven to work — validates multi-signal approach | arXiv 2025 |
| 9 | [NotaGen](https://arxiv.org/abs/2502.18008) (Wang et al., 2025) | CLaMP-DPO for symbolic music quality — proves DPO works for music | IJCAI 2025 |
| 10 | [CMI-RewardBench](https://arxiv.org/abs/2603.00610) (2026) | Standardized music reward benchmark — our evaluation standard | arXiv 2026 |
| 11 | [MusicFM as Booster](https://arxiv.org/abs/2411.01135) (Won et al., 2024) | Foundation model boosting transcription to 83% F1 — potential upgrade path | arXiv 2024 |
| 12 | [DPO](https://arxiv.org/abs/2305.18290) (Rafailov et al., 2023) | Core RL algorithm — our primary optimization method | NeurIPS 2023 |
| 13 | [CTAG](https://arxiv.org/abs/2406.00294) (ICML 2024) | Text-to-synth-params via SynthAX — validates differentiable proxy approach | ICML 2024 |
| 14 | [Token-Based Audio Inpainting](https://arxiv.org/abs/2507.08333) (2025) | Discrete diffusion for music inpainting — codec-based artifact repair | arXiv 2025 |
| 15 | [Human-CLAP](https://arxiv.org/abs/2506.23553) (2025) | CLAP fine-tuned on subjective scores — improved text-alignment reward | arXiv 2025 |

---

## 8. Minimum Viable Tech Stack

Only proven, necessary tools. No "we might also use."

| Component | Tool | License | Role |
|-----------|------|---------|------|
| **Transcription** | YourMT3+ | Open source | Multi-instrument audio-to-MIDI |
| **Source separation** | HT-Demucs v4 (6-stem) | MIT | Isolate stems before transcription |
| **Headless VSTi host** | DawDreamer 0.8.4 | GPLv3 | Render MIDI through VSTi |
| **Synthesizer (FM)** | Dexed | GPLv3 | Bass/keys rendering, sound matching baseline |
| **Synthesizer (hybrid)** | Surge XT | GPLv3 | Electronic sounds, 2800+ presets |
| **Sampler** | sfizz + VSCO 2 CE | BSD + CC0 | Acoustic/orchestral rendering |
| **Effects** | Pedalboard | GPLv3 | Reverb, EQ, compression, limiting |
| **Enhancement model** | SonicMaster (fork) | Open source | Text-conditioned audio enhancement |
| **Pitch bend** | Basic Pitch | Apache 2.0 | Coarse pitch bend on vocal/string stems |
| **Velocity refinement** | Score-Informed Transformer | Open source | Post-processing velocity accuracy |
| **Eval: distributional** | MAD metric | Open source | Checkpoint selection (tau=0.62) |
| **Eval: per-sample** | MAA (audiobox-aesthetics) | Open source | Production quality scoring |
| **Eval: alignment** | CLAP (LAION) | Open source | Text-audio alignment |
| **Eval: artifacts** | auraloss (MR-STFT) | Open source | Artifact detection gate |
| **Eval: human** | Prolific | Service | Pairwise preference collection |
| **RL algorithm** | DPO (standard implementation) | Open source | Offline preference optimization |

---

## 9. Open Questions

1. **What is YourMT3+'s actual F1 on Suno-generated audio?** No one has measured this. The MVE answers it. If below 50%, the MIDI path is dead.

2. **What is the quality of Suno's MIDI export?** Suno describes it as "analyzing audio" — likely transcription, not ground truth. Quality unknown. Must measure.

3. **Does any per-sample metric correlate > tau 0.3 with human quality judgments on AI-generated music?** All existing validation is on human-created or cleanly-generated music. AI audio is a different distribution.

4. **Can SonicMaster-style enhancement transfer to AI-specific artifacts?** SonicMaster was trained on generic degradations. AI artifacts may require different treatment.

5. **Is the "studio quality" target well-defined enough to optimize?** 60% inter-rater agreement on music quality means the ground truth itself is noisy. Can RL optimize against this?

6. **Will Suno v6/v7 close the quality gap before MIDIForge ships?** Suno has hundreds of millions in funding and 50-100+ engineers. If they add native studio quality, MIDIForge's raison d'etre shrinks to customization/style-transfer.

7. **Does policy trained on soundfont rendering transfer to VSTi rendering?** This is the linchpin of the RL compute strategy. If it doesn't transfer, all RL training is wasted.

8. **Who is the user?** Music producers customizing AI output? AI companies improving their pipeline? Researchers? Different users need different things. Not specified.

9. **How well does CLAP embedding similarity correspond to timbral similarity for preset retrieval?** CLAP was trained for text-audio alignment, not timbre matching. May need fine-tuning or alternative embeddings.

10. **What happens when Suno changes their model?** Model updates shift the audio distribution. Degradation functions may need re-characterization. Domain adaptation may need re-training. How often? At what cost?

---

## 10. Appendix: Full Debate Trail

### A. Transcription Quality Claims

**Original claim (Agent 1 v1):** "Expected accuracy: Note onset F1 of 80-90% on AI-generated music."

**DA Round 1 attack:** "This number is pulled from thin air. Zero evidence. The closest comparable (Kwon et al.) achieved only 57% F1 on Slakh mixtures."

**Agent 1 v2 defense:** Retracted the number entirely. "I refuse to give a number without measurement." Revised to "55-75% Multi F1 range" marked [SPECULATIVE]. Added MVE with go/no-go gate.

**DA Round 2 verdict:** "The honest range of 55-75% is still speculative. The lower bound (55%) is from Slakh (clean synthetic), not AI audio. AI audio could easily be below 50%." But approved the MVE approach.

**VERDICT: Original claim KILLED. MVE-first approach APPROVED.**

---

### B. Suno MIDI Export as Training Data

**Original claim (Agent 1 v1):** "Feasibility: HIGH. Directly actionable."

**DA Round 1 attack:** "If Suno MIDI is garbage, the entire pipeline collapses. The plan depends on the quality of something it hasn't measured."

**Agent 1 v2 defense:** Added explicit go/no-go gate: Suno MIDI F1 > 70% or kill Idea A. 2-week implementation plan with manual annotation of 10 songs as ground truth.

**DA Round 2 verdict:** Accepted the gated approach.

**VERDICT: CONDITIONAL SURVIVAL. Gated on F1 > 70%.**

---

### C. RL Compute Feasibility

**Original claim (Agent 2 v1):** "Total estimated budget: 200-600 A100-hours. $400-$1,200 for full training."

**DA Round 1 attack:** "Laughably optimistic. Full-song VSTi GRPO requires 37 days of continuous rendering per 1000 RL steps. A100 GPU hours are irrelevant when the bottleneck is CPU-only VSTi rendering."

**Agent 2 v2 defense:** Conceded. Accepted DA's math. Revised: "Full-song VSTi GRPO is infeasible for a small team." Recommended DPO (offline, one-time batch render) as primary. Soundfont-only RL as secondary.

**Agent 3 v2 added:** Detailed rendering speed estimates. 10-second clips with 8-core parallelism: ~4.5 hours. Full songs: ~38 hours with 8 cores. But flagged all estimates as [SPECULATIVE — needs benchmarking].

**DA Round 2 verdict:** "All rendering speed benchmarks are [SPECULATIVE]. If Surge XT renders at 5x RT instead of 50x RT, estimates multiply by 10x."

**VERDICT: Full-song online RL KILLED. DPO or 10-second-clip RL CONDITIONALLY APPROVED pending benchmarks.**

---

### D. Reward Signal Validity

**Original claim (Agent 5 v1):** "Tier 1 Always-On Reward: MAA-PQ, weight 0.25."

**DA Round 1 attack:** "FAD achieves tau=0.14 — barely above random. MAA has 10-second window. You document why metrics are unreliable, then recommend using them anyway."

**Agent 5 v2 defense:** Demoted MAA-PQ to Tier 2. Promoted SongEval. Introduced hard gates (artifact detection, diversity floor) separate from soft rewards. Added kill criterion: tau < 0.3 on AI-generated music -> abandon online RL.

**DA Round 2 verdict:** "SongEval models trained on full-length songs but RL rollouts are 10-30 seconds. Kill criterion tau < 0.3 still allows 35% noise. Human-CLAP measures text-alignment, not production quality, yet weighted at 0.30."

**VERDICT: PARTIALLY RESOLVED. Hard gates are sound. Soft reward validity still unproven on AI-generated music. MVE must validate before any RL training.**

---

### E. Codec-Based Approach

**Original claim (Agent 4 v1):** "Token-based inpainting could be extended to selective replacement of token subsequences."

**DA Round 1 attack:** "The cited paper demonstrates only 750ms gaps on simple polyphonic music. 'Replace a measure' is 2.67x beyond evidence. You argue for and against the codec approach simultaneously."

**Agent 4 v2 defense:** Retracted "replace a measure" and "instrument-specific editing." Cited longer inpainting (1.5s). Resolved contradiction by demoting codec to "supplementary technique" for 3 specific tasks (timbre conditioning, artifact inpainting, quality upscaling).

**DA Round 2 verdict:** "The bridge model between SemantiCodec and WavTokenizer is the entire research contribution, and it has zero precedent." But accepted the narrowed scope and MVE approach.

**VERDICT: DEMOTED from primary to contingent experiment. Three specific use cases survive with kill criteria.**

---

### F. VSTi Quality Ceiling

**Original claim (Agent 3 v1):** Implicit assumption that VSTi rendering produces better audio than AI generators.

**DA Round 1 attack:** "Free VSTi can only produce convincing electronic/synthetic music, not orchestral, acoustic, or hybrid genres."

**Agent 3 v2 defense:** Conceded. Scoped v1 to electronic genres. Proposed hybrid rendering (keep Suno vocals/acoustic via Demucs, re-render only synth elements).

**DA Round 2 verdict:** "Hybrid approach adds pipeline complexity — two things that can go wrong instead of one." But accepted the genre scoping.

**VERDICT: Genre scoping APPROVED. Hybrid approach CONDITIONALLY APPROVED — must validate that Demucs separation quality is sufficient for the stems being preserved.**

---

### G. Differentiable Synth to Real VSTi Transfer

**Original claim (Agent 3 v1):** "SynthAX + CTAG demonstrates exactly our text-to-instrument pipeline. 80,000x speedup makes gradient-based parameter search practical."

**DA Round 1 attack:** "SynthAX is a toy synthesizer with 78 parameters producing medium-fidelity sounds. The report simultaneously proposes diff-synth-to-VSTi transfer and acknowledges it will likely fail."

**Agent 3 v2 defense:** Conceded. Dropped as primary approach. Replaced with preset retrieval + CMA-ES. SynthAX retained only as "gradient proxy for coarse parameter exploration."

**DA Round 2 verdict:** "SynthAX proxy value is slightly oversold but acceptable as non-primary approach."

**VERDICT: Diff-synth transfer as primary KILLED. Preset retrieval APPROVED. SynthAX as tertiary proxy CONDITIONALLY RETAINED.**

---

### H. The "Will Suno Just Fix This?" Problem

**Original concern (DA v1):** "If Suno v6 or v7 achieves native studio quality, MIDIForge's entire raison d'etre evaporates."

**Agent 6 v2 response:** "What Suno WON'T do: open-source their enhancement pipeline, support arbitrary text-conditioned enhancement as post-processing, provide per-user customization of production aesthetics."

**DA Round 2 verdict:** "'Suno won't do mastering' argument is weak. Suno already has editing tools. The distance from 'editing tools' to 'automatic mastering' is small." But acknowledged that open-source enhancement has network effects Suno can't replicate.

**VERDICT: UNRESOLVED. Suno competition is the highest-impact existential risk. Mitigation: focus on customization over quality uplift; build modular components with standalone value; target open-source community.**

---

*Final research survey compiled 2026-03-16. Two rounds of adversarial scrutiny applied across 6 specialist agents. All claims evidence-tagged. Kill criteria defined for every major decision point.*
