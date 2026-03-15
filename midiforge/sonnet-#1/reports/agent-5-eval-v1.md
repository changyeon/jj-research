# MIDIForge Eval Architecture: Reward Signal Design for Studio-Quality Music RL

**Agent 5 — Eval Architect Report v1**
**Date: 2026-03-16**

---

## Table of Contents

1. [Objective Metrics](#1-objective-metrics)
2. [Learned Quality Models](#2-learned-quality-models)
3. [Human Evaluation](#3-human-evaluation)
4. [Reward Design for RL](#4-reward-design-for-rl)
5. [Music-Specific Dimensions](#5-music-specific-dimensions)
6. [Radical Ideas](#6-radical-ideas)
7. [Honest Weaknesses](#7-honest-weaknesses)

---

## 1. Objective Metrics

### 1.1 Frechet Audio Distance (FAD)

**What it is:** A reference-free distributional metric that computes the Frechet distance between Gaussian-fitted embeddings of generated audio and a reference corpus. Originally proposed by [Kilgour et al., 2018](https://arxiv.org/abs/1812.08466).

**Correlation with human judgment:** Moderate. With a correlation coefficient of ~0.52, FAD correlates more closely with human perception than SDR, cosine distance, or magnitude L2 distance. However, this is heavily dependent on:
- **Embedding model choice:** CLAP-LAION-music embeddings outperform VGGish for music. MERT embeddings are also promising.
- **Reference set quality:** The commonly-used MusicCaps dataset contains low-quality entries, resulting in poor FAD-human correlation. High-quality studio reference sets (MusCC, FMA-Pop) yield much better results.
- **Sample size bias:** Small sample sizes degrade FAD reliability; extrapolation to infinite sample size is recommended.

**Critical finding (2025):** The [MAD metric](https://arxiv.org/abs/2503.16669) (MAUVE Audio Divergence) dramatically outperforms FAD on human preference correlation: **MAD achieves tau=0.62 vs FAD tau=0.14** on the MusicPrefs dataset. MAD also achieves average rank correlation of 0.84 vs 0.49 for FAD on synthetic meta-evaluations.

**Verdict for MIDIForge:** FAD is necessary but insufficient. Use FAD with CLAP-LAION-music or MERT embeddings and a curated high-quality reference set. Strongly consider MAD as a replacement or complement.

**Key tool:** [google-research/frechet-audio-distance](https://github.com/google-research/frechet-audio-distance)

---

### 1.2 CLAP Score (Contrastive Language-Audio Pretraining)

**What it is:** Computes cosine similarity between text and audio embeddings in CLAP's joint space. Measures text-audio alignment rather than pure quality.

**Correlation with human judgment:** Low for quality assessment. [Human-CLAP (2025)](https://arxiv.org/abs/2506.23553) demonstrates that standard CLAPScore has **low correlation with human subjective evaluation scores**. Human-CLAP improves Spearman's rank correlation coefficient (SRCC) by more than 0.25 over conventional CLAP by training with subjective evaluation scores.

**Verdict for MIDIForge:** Use CLAPScore for text-adherence reward only, not quality. Consider fine-tuning CLAP on human quality judgments (Human-CLAP approach) for a quality-correlated variant.

**Key tools:**
- [LAION-AI/CLAP](https://github.com/LAION-AI/CLAP)
- [microsoft/CLAP](https://github.com/microsoft/CLAP)

---

### 1.3 Multi-Resolution STFT Loss (MR-STFT)

**What it is:** Aggregates spectral distance across multiple STFT configurations (varying FFT sizes, window sizes, hop lengths) to capture both temporal and spectral fidelity without requiring phase coherence.

**Correlation with human judgment:** Good for low-level audio fidelity (artifact detection, distortion, aliasing). Less meaningful for higher-level musical quality.

**Use case for MIDIForge:** Best as a **training loss or low-level quality gate** rather than a holistic reward signal. Effective at catching synthesis artifacts.

**Key tool:** [csteinmetz1/auraloss](https://github.com/csteinmetz1/auraloss) — PyTorch library of audio-focused losses including MR-STFT, multi-scale mel spectrogram, and more.

---

### 1.4 ViSQOL (Virtual Speech Quality Objective Listener)

**What it is:** Full-reference metric from Google/University of Dublin. Converts audio to spectrograms and compares using neurogram similarity index (NSIM). [ViSQOLv3](https://github.com/google/visqol) supports both speech and audio modes.

**Correlation with human judgment:** High for codec evaluation, moderate for music. Designed primarily for compression artifacts, not compositional quality. Audio mode extends applicability beyond speech.

**Verdict for MIDIForge:** Useful as a **codec/synthesis quality check** — can verify the MIDI-to-audio rendering pipeline isn't introducing artifacts. Not suitable as a primary reward signal for musical quality.

---

### 1.5 PESQ (Perceptual Evaluation of Speech Quality)

**What it is:** ITU-T standardized (2001) full-reference metric for narrowband telephony quality.

**Correlation with human judgment:** High for speech in telephony conditions. **Poor for music** — designed for narrowband speech, not broadband music. Does not account for musical structures, harmonics, or production quality.

**Verdict for MIDIForge:** Do not use. Fundamentally wrong domain.

---

### 1.6 DNSMOS (Deep Noise Suppression MOS)

**What it is:** Microsoft's non-intrusive DNN-based speech quality predictor. Provides SIG (signal quality), BAK (background noise), and OVRL (overall) sub-scores.

**Correlation with human judgment:** Good for speech denoising evaluation. **Not validated for music.**

**Verdict for MIDIForge:** Potentially useful as a noise/artifact detector for generated audio, but not as a primary quality signal. The SIG/BAK decomposition could inform an artifact-detection sub-reward.

---

### 1.7 NISQA (Non-Intrusive Speech Quality Assessment)

**What it is:** Multitask neural network predicting overall MOS plus four dimensions: Noisiness, Coloration, Discontinuity, Loudness.

**Correlation with human judgment:** Good for speech. The four-dimensional decomposition is architecturally interesting for music (imagine: Noisiness -> artifact detection, Discontinuity -> temporal coherence, Coloration -> timbre fidelity).

**Verdict for MIDIForge:** Not directly applicable, but the **multi-dimensional decomposition architecture** is a template worth emulating for a music-specific quality model.

---

### 1.8 Summary Table: Objective Metrics

| Metric | Type | Human Corr. (Music) | Reference Needed | Best For |
|--------|------|---------------------|------------------|----------|
| FAD | Distributional | Moderate (0.52) | Yes (corpus) | Distribution-level quality |
| MAD | Distributional | **High (0.62 tau)** | Yes (corpus) | Distribution-level quality |
| CLAPScore | Embedding sim. | Low (quality) | No | Text adherence |
| MR-STFT | Spectral | Good (fidelity) | Yes (pair) | Artifact detection |
| ViSQOL | Spectral/NSIM | Moderate (music) | Yes (pair) | Codec quality |
| PESQ | Perceptual | Poor (music) | Yes (pair) | Speech only |
| DNSMOS | Neural MOS | N/A (music) | No | Noise detection |
| NISQA | Neural MOS | N/A (music) | No | Multi-dim speech quality |

---

## 2. Learned Quality Models

### 2.1 Meta Audiobox Aesthetics (MAA)

**Paper:** [Meta Audiobox Aesthetics (Feb 2025)](https://arxiv.org/abs/2502.05139)
**Code:** [facebookresearch/audiobox-aesthetics](https://github.com/facebookresearch/audiobox-aesthetics)

**Four scoring axes (10-point scale each):**
1. **Production Quality (PQ):** Technical soundness, clarity, fidelity, spectral balance, spatialization
2. **Production Complexity (PC):** Richness and diversity of compositional/production elements
3. **Content Enjoyment (CE):** Subjective artistic engagement, expressiveness, creativity
4. **Content Usefulness (CU):** Appropriateness for reuse, adaptability as source material

**Training data:** AES-Natural dataset with 4-axis labels for 2,950 audio samples. Extended to 97,000 annotated clips for the full model.

**Critical limitation (identified by SMART):** **10-second receptive field** — cannot evaluate patterns longer than 10 seconds (musical structure, development, repetition). This is catastrophic for evaluating full compositions.

**Practical concern:** [Cyanite.ai review (Feb 2026)](https://cyanite.ai/2026/02/12/meta-audiobox-aesthetics-review/) raises questions about whether MAA can truly rate music quality, noting the model was trained primarily on diverse audio types, not specifically on professional music production standards.

**Verdict for MIDIForge:** MAA's PQ axis is directly useful as a reward component for production quality. CE is interesting but risky (subjective). The 10-second window is a critical limitation — would need windowed aggregation with temporal weighting.

---

### 2.2 SMART (Symbolic Music Audio Reward Tuning)

**Paper:** [SMART (Apr 2025)](https://arxiv.org/abs/2504.16839)

**Architecture:** Uses MAA as the reward model to fine-tune a causal Transformer (Phi-3 architecture) on piano MIDI via GRPO (Group Relative Preference Optimization).

**Key findings:**
- RL with MAA rewards improves average subjective ratings in listening studies (14 participants)
- **Over-optimization dramatically reduces diversity of outputs** — a direct demonstration of Goodhart's Law in music RL
- The 10-second MAA window cannot capture long-range musical structure

**Verdict for MIDIForge:** SMART is the closest prior work to our approach. Its failures are instructive: we must build diversity preservation directly into the reward, and we need quality models that operate on longer time horizons.

---

### 2.3 CMI-RewardBench (Mar 2026)

**Paper:** [CMI-RewardBench](https://arxiv.org/abs/2603.00610)
**Code:** [Haiwen-Xia/CMI-RewardBench](https://github.com/Haiwen-Xia/CMI-RewardBench)

**What it is:** The first unified benchmark for evaluating music reward models across:
- Musicality
- Text-music alignment
- Compositional instruction alignment

**Datasets:**
- **CMI-Pref-Pseudo:** 110k pseudo-labeled preference samples
- **CMI-Pref:** 4,027 human-annotated pairs by 31 experts across diverse genres, instruments, and multimodal prompts (including lyrics and audio-to-audio)

**Models:** CMI reward models (CMI-RMs) — parameter-efficient reward model family processing heterogeneous inputs.

**Verdict for MIDIForge:** This is the state-of-the-art benchmark. Our reward model must be evaluated on CMI-RewardBench. The CMI-Pref dataset is valuable for training. The 110k pseudo-labeled set could bootstrap our reward model before human annotation.

---

### 2.4 SongEval (May 2025)

**Paper:** [SongEval](https://arxiv.org/abs/2505.10793)
**Dataset:** [ASLP-lab/SongEval on HuggingFace](https://huggingface.co/datasets/ASLP-lab/SongEval)
**Challenge:** [ICASSP 2026 Automatic Song Aesthetics Evaluation Challenge](https://aslp-lab.github.io/Automatic-Song-Aesthetics-Evaluation-Challenge/)

**Five dimensions (5-point scale):**
1. Overall coherence
2. Memorability
3. Naturalness of vocal breathing and phrasing
4. Clarity of song structure
5. Overall musicality

**Scale:** 2,399 songs, 140+ hours, rated by 16 professional annotators, English + Chinese, 9 genres.

**Verdict for MIDIForge:** The five-dimensional decomposition (especially coherence and structure clarity) addresses gaps in MAA. Models trained on SongEval outperform Audiobox Aesthetics in predicting human-perceived musical quality. Strongly consider SongEval-trained models as reward components.

---

### 2.5 MR-FlowDPO Multi-Reward Framework

**Paper:** [MR-FlowDPO (Dec 2025)](https://arxiv.org/abs/2512.10264)
**Code:** [lonzi/mrflow_dpo](https://github.com/lonzi/mrflow_dpo)

**Three reward dimensions:**
1. **Text alignment** (CLAP-based)
2. **Audio production quality** (MAA Production Quality)
3. **Semantic consistency** (novel scoring using self-supervised representations for rhythmic stability)

**Results:** MR-FlowDPO-1B leads MelodyFlow-1B by +16.7% overall and +43.3% in quality (95% confidence).

**Verdict for MIDIForge:** This is the template for multi-reward combination. The three-axis approach (alignment + production + semantic) is a strong starting point, but we should add temporal coherence and instrument realism dimensions.

---

### 2.6 Other Notable Models

| Model | Description | Link |
|-------|-------------|------|
| **AudioMOS Challenge 2025** | First challenge for automatic subjective quality prediction of synthetic audio (text-to-music) | [arxiv](https://arxiv.org/html/2509.01336v1) |
| **Human-CLAP** | CLAP fine-tuned on subjective evaluation scores; +0.25 SRCC improvement | [arxiv](https://arxiv.org/abs/2506.23553) |
| **MAD (MAUVE Audio Divergence)** | Reference-based metric with 0.84 avg rank correlation on musical desiderata | [arxiv](https://arxiv.org/abs/2503.16669) |

---

## 3. Human Evaluation

### 3.1 MusicPrefs (183k clips)

**Paper:** [Aligning Text-to-Music Evaluation with Human Preferences (Mar 2025)](https://arxiv.org/abs/2503.16669)

- **Scale:** 183,000 clips with crowdsourced pairwise ratings
- **Dimensions:** Fidelity and musicality
- **Significance:** First open-source dataset of human preferences for text-to-music generation
- **Key result:** MAD correlates at tau=0.62 on MusicPrefs vs FAD at tau=0.14

**Use for MIDIForge:** Primary benchmark for validating our reward model's alignment with human preferences at scale.

---

### 3.2 MusicEval (2,748 clips)

**Paper:** [MusicEval (Jan 2025)](https://arxiv.org/abs/2501.10811)
**Dataset:** [BAAI/MusicEval on HuggingFace](https://huggingface.co/datasets/BAAI/MusicEval)

- **Scale:** 2,748 clips from 31 models (21 systems), 384 text prompts, 13,740 expert ratings from 14 music experts
- **Dimensions:** Overall musical impression + text-prompt alignment
- **Duration:** 16.62 hours total, mono audio
- **License:** CC BY-NC 4.0

**Use for MIDIForge:** Expert-rated validation set for reward model calibration. Five annotators per clip provides robust inter-rater reliability estimates.

---

### 3.3 MUSHRA Protocol

**Standard:** [ITU-R BS.1534-3](https://en.wikipedia.org/wiki/MUSHRA)

**Protocol details:**
- Multiple Stimuli with Hidden Reference and Anchor
- Continuous quality scale 0-100 (Bad/Poor/Fair/Good/Excellent)
- Hidden reference + low-quality anchor (3.5 kHz LP) + optional mid-quality anchor (7 kHz LP)
- Listeners rate all stimuli simultaneously with reference available
- Excerpts: ~10 seconds, max 12 seconds
- 1.5x systems as number of items (8-12 items typical)
- Panel: ~20 experienced listeners with verified audiometric thresholds
- **Statistical advantage:** Requires fewer participants than MOS due to paired comparisons

**Limitations for music generation:**
- Designed for codec evaluation (intermediate quality)
- Listeners anchor to labeled reference, penalizing prosodically different but equally good outputs
- 10-12 second excerpts miss long-range structure
- Max 5-12 items per page degrades reliability

**Recommendation for MIDIForge:** Use MUSHRA for **A/B production quality** comparisons (comparing rendering pipelines, synthesis quality). Use pairwise preference (Bradley-Terry) for overall musical quality where there's no clear "reference."

**Tool:** [webMUSHRA](https://openresearchsoftware.metajnl.com/articles/10.5334/jors.187) — open-source web-based listening test framework.

---

### 3.4 A/B Test Best Practices

Based on [MusicRL](https://arxiv.org/abs/2402.04229) and current literature:

1. **Pairwise preference** is more reliable than absolute ratings for music (lower cognitive load, higher consistency)
2. **Minimum 300k pairs** for training a reliable reward model (MusicRL collected 300k)
3. **Attention checks:** Include obvious quality differences as sanity checks
4. **Annotator agreement:** Music generation achieves only **~60% annotator agreement** (vs 75% for text summarization) — inherently more subjective
5. **Expert vs crowd:** Expert ratings on MusicEval and SongEval provide more consistent signal; crowd ratings (MusicPrefs) provide scale
6. **Balanced presentation:** Randomize order, equalize loudness, blind conditions
7. **Multi-dimensional rating:** Collect ratings on multiple axes (quality, alignment, enjoyment) — single-axis conflates dimensions

---

### 3.5 Active Learning to Reduce Annotations

**Key insight from [Preference-Based Learning in Audio (Nov 2025)](https://arxiv.org/abs/2511.13936):**

- Active learning can reduce annotation needs by **30-70%** while maintaining target accuracy
- **Uncertainty sampling:** Select pairs where the current reward model is most uncertain
- **Diversity sampling:** Ensure coverage across genres, tempos, instruments
- **Top-K Entropy:** Prioritize most uncertain segments (from bioacoustics literature, applicable here)
- **Hybrid strategy:** Use MAA/SongEval pseudo-labels for bulk, reserve human annotation for uncertain/high-disagreement cases

**MusicRL's approach:** Multi-reward framework uses human preferences only for overall quality, automated metrics for specific attributes — strategic deployment of expensive human judgment.

**Recommendation for MIDIForge:** Start with CMI-Pref-Pseudo (110k pseudo-labeled), bootstrap a reward model, then use active learning (uncertainty + diversity) to select the most informative pairs for expert annotation. Budget ~5k expert-annotated pairs as a validation floor.

---

## 4. Reward Design for RL

### 4.1 Multi-Signal Combination

**Recommended reward architecture (based on MR-FlowDPO + SongEval + MAA):**

```
R_total = w1 * R_production_quality   (MAA-PQ or SongEval-trained)
        + w2 * R_text_alignment        (CLAP / Human-CLAP)
        + w3 * R_temporal_coherence    (SongEval coherence or custom)
        + w4 * R_instrument_realism    (instrument-specific discriminator)
        + w5 * R_semantic_consistency  (self-supervised repr. similarity)
        + w6 * R_diversity_bonus       (entropy/novelty regularizer)
        - w7 * D_KL(pi || pi_ref)     (KL penalty)
```

**Weight scheduling:** Start with high w7 (KL) and w6 (diversity), gradually shift toward quality weights as training stabilizes. This prevents early collapse into degenerate modes.

**Normalization:** Normalize each reward component to zero mean, unit variance across batches to prevent any single signal from dominating.

---

### 4.2 Reward Shaping

Based on [reward shaping for RLHF (Feb 2025)](https://arxiv.org/html/2502.18770v1):

- **Clipping:** Clip extreme reward values to prevent reward hacking on outliers
- **Rescaling:** Map rewards to bounded range [-1, 1] to stabilize PPO/GRPO updates
- **Potential-based shaping:** Add intermediate rewards for partial quality milestones (e.g., absence of artifacts at early decoding steps) — provably does not change optimal policy under certain conditions
- **Temporal discounting:** Weight rewards by position — punish artifacts in onsets/transients more heavily than in sustained sections

---

### 4.3 KL Regularization

**Standard approach from [MusicRL (Feb 2024)](https://arxiv.org/abs/2402.04229):**

```
R_regularized = R_quality - beta * D_KL(pi_theta || pi_ref)
```

**Key lessons:**
- Beta too low -> reward hacking, mode collapse, loss of diversity (SMART demonstrated this catastrophically)
- Beta too high -> no improvement over base model
- **Adaptive beta:** Increase beta when diversity metrics drop below threshold
- [Catastrophic Goodhart (ICLR 2024)](https://openreview.net/forum?id=UXuBzWoZGK) shows that KL regularization alone **does not mitigate heavy-tailed reward misspecification** — if the reward model has systematic biases, KL won't save you

**Recommendation:** Use KL regularization as a necessary safeguard but do not rely on it alone. Combine with diversity rewards and discriminator-based constraints.

---

### 4.4 Discriminator-Based Rewards (GAPT)

**Paper:** [GAPT: Generative Adversarial Post-Training (Nov 2025)](https://arxiv.org/html/2511.17879)

**Architecture:**
- Train a discriminator to distinguish policy-generated audio from real data
- Discriminator provides a "realism" reward complementary to the task reward
- **Two-phase optimization:** Warm up discriminator, then adaptively update only when policy meaningfully improves realism
- The discriminator and coherence reward provide **complementary constraints** that mitigate reward hacking:
  - Repetitive outputs that exploit coherence reward -> low realism reward
  - Outputs chasing realism but ignoring melody -> poor coherence reward

**Results in music:** Improved diversity, harmonic coherence, adaptation speed, and perceived agency in real-time musical accompaniment.

**Verdict for MIDIForge:** GAPT's dual-constraint approach is highly relevant. A discriminator trained on professional music productions could serve as a "studio quality" detector, complementing the learned reward model. The adversarial dynamic naturally combats mode collapse.

---

### 4.5 RL Algorithm Choice

| Algorithm | Used By | Pros | Cons |
|-----------|---------|------|------|
| **PPO** | MusicRL | Well-studied, stable | Requires value function, expensive |
| **GRPO** | SMART | No value function needed, group-relative | Less sample efficient |
| **DPO** | MR-FlowDPO | Single-stage, no explicit reward model | Requires preference pairs, less flexible |
| **GAPT** | GAPT | Anti-reward-hacking | Complex training dynamics |

**Recommendation:** Start with **GRPO** (simpler than PPO, proven in SMART) for initial experiments. Move to **PPO + GAPT discriminator** for the final system. Consider DPO for specific sub-tasks (e.g., style transfer).

---

## 5. Music-Specific Dimensions

### 5.1 Instrument Realism

**Challenge:** Different instruments have drastically different quality signatures. A piano model and a strings model fail in different ways.

**Approaches:**
- **Instrument-specific discriminators:** Train binary classifiers on real vs. synthetic audio per instrument family
- **Aliasing detection:** [Aliasing-Free Neural Audio Synthesis (Dec 2025)](https://arxiv.org/html/2512.20211) identifies specific artifacts: folded-back aliasing from nonlinear activations, mirrored artifacts from ConvTranspose upsampling, tonal ringing artifacts
- **Timbre embeddings:** Use instrument classification models (e.g., from OpenL3, MERT) as feature extractors; compare timbre embedding distributions between generated and reference instruments

**Practical approach:** Multi-resolution STFT analysis focused on attack transients (most revealing of instrument realism), plus a per-instrument-family discriminator.

---

### 5.2 Mix Quality

**Dimensions:**
- **Spectral balance:** EQ distribution across frequency bands should match genre norms
- **Dynamic range:** Appropriate compression/limiting for genre
- **Stereo imaging:** Spatial distribution, mono compatibility
- **Loudness:** LUFS compliance (varies by platform/genre)

**Automated assessment:** MAA's Production Quality axis partially captures this. Additionally, the self-supervised mixing parameter estimation approach ([Audio Mixing Inversion](https://www.mi-research.net/en/article/doi/10.1007/s11633-023-1441-9)) can extract mixing parameters from generated audio for comparison with professional references.

---

### 5.3 Temporal Coherence

**The core unsolved problem.** Current reward models (MAA: 10s window) cannot evaluate:
- Verse-chorus-bridge structure
- Thematic development and recapitulation
- Melodic motif consistency across sections
- Harmonic progression logic over minutes

**Approaches:**
- **Hierarchical evaluation:** Evaluate at multiple time scales (bar, phrase, section, whole song)
- **Self-similarity matrices:** Compare SSM of generated piece to SSMs of genre-matched references
- **SongEval coherence dimension:** Purpose-built for this, but requires human annotation
- **Perplexity-based:** Use a language model trained on music sequences; lower perplexity = more coherent structure

**Key reference:** [YuE (Mar 2025)](https://arxiv.org/html/2503.08638v2) — structural coherence in music can emerge from training on prolonged temporal contexts without explicit structure tokens.

---

### 5.4 Artifact Detection

**Common artifacts in neural audio synthesis:**
1. **Aliasing:** Folded-back frequencies from nonlinear activations
2. **Mirroring:** Low-frequency copies in high-frequency region from transposed convolutions
3. **Tonal ringing:** Constant-frequency artifacts from upsampling
4. **Spectral holes:** Missing frequency bands
5. **Clicks/pops:** Discontinuities at frame boundaries
6. **Metallic timbre:** Characteristic of vocoder artifacts

**Detection approaches:**
- **No-reference artifact detection:** [Higham et al., WACV 2022](https://openaccess.thecvf.com/content/WACV2022W/VAQ/papers/Higham_A_No-Reference_Model_for_Detecting_Audio_Artifacts_Using_Pretrained_Audio_WACVW_2022_paper.pdf) — pretrained audio models for artifact detection
- **Synthetic audio detection:** RawNet2 with multitask learning achieves <0.2% EER in distinguishing real from synthetic audio
- **Anti-aliasing modules:** [Pupu-Vocoder/Pupu-Codec](https://arxiv.org/html/2512.20211) demonstrate aliasing-free synthesis

**Recommendation:** Build a dedicated artifact detector as a binary reward gate — if artifacts are detected above threshold, heavily penalize. This prevents the reward model from optimizing for "quality" while ignoring obvious synthesis failures.

---

## 6. Radical Ideas

### 6.1 Quality Diff Model: Predict Time-Frequency Improvement Maps

**Concept:** Instead of predicting a single quality score, train a model to predict a **spectrogram-level quality improvement map** — a 2D (time x frequency) tensor showing where and how much quality improvement is needed.

**Architecture:**
- Input: Generated audio spectrogram
- Output: Per-bin quality deficit map (like a residual prediction)
- Training: Pairs of (degraded, professional) spectrograms from mixing/mastering chains
- Loss: L1 distance to actual spectral difference between before/after mastering

**RL integration:** Use the predicted deficit map as a dense reward signal rather than a sparse scalar. The generator receives gradient information about **which specific time-frequency regions** need improvement, dramatically accelerating learning.

**Inspiration:** Analogous to pixel-level quality maps in image super-resolution (LPIPS-local) and residual prediction in diffusion models. Also draws from [time-frequency domain fusion enhancement](https://openreview.net/forum?id=nrt0w3gJ3f) research.

**Feasibility:** HIGH. Training data exists (multitrack sessions with pre/post-mastering versions). Architecture is straightforward (U-Net on spectrograms). Novel application to RL reward.

---

### 6.2 Multimodal LLM as Judge

**Concept:** Use GPT-4o, Gemini 2.5 Pro, or similar audio-capable LLMs as reward models, providing natural language quality assessments that can be parsed into reward signals.

**Current state:**
- GPT-4o achieves 50.8% exact agreement and 83.8% +/-1 agreement with human scores as a judge
- Gemini 2.5 Pro shows strong performance on symbolic music (MIDI) perception tasks
- Both models struggle to "listen" reliably to raw audio — stronger on symbolic data
- [Evaluating MLLMs on Core Music Perception Tasks (Oct 2025)](https://arxiv.org/html/2510.22455)

**Architecture:**
```
Generated MIDI -> Render to Audio -> Multimodal LLM -> JSON score
                                  -> "Rate this on: realism (1-10),
                                     mix quality (1-10),
                                     structural coherence (1-10)"
```

**Advantages:**
- Captures holistic, hard-to-formalize quality judgments
- Natural language rationale provides interpretable feedback
- Can be prompted for genre-specific or context-specific evaluation
- Zero-shot generalization across styles

**Risks:**
- Expensive per-sample inference (latency + cost)
- Non-differentiable — requires REINFORCE-style gradient estimation
- LLM quality judgments may reflect training data biases, not true musical quality
- Current audio understanding is weak; may improve rapidly

**Feasibility:** MEDIUM. Use as a validation oracle and for generating pseudo-labels, not as a real-time RL reward. Could become primary reward as audio LLM capabilities improve.

---

### 6.3 Self-Supervised Training on Production Stages

**Concept:** Train a quality model that understands the **progression from rough demo to professional master** by learning from paired production stages.

**Data pipeline:**
1. Collect multitrack sessions with version history (demo -> arrangement -> mix -> master)
2. Train a model to predict "production stage" given audio
3. The model implicitly learns what differentiates amateur from professional production
4. Use the predicted "production advancement score" as a reward

**Architecture options:**
- Contrastive learning: Same song at different stages = positive pairs
- Ordinal regression: Predict stage ordering (demo < rough mix < mix < master)
- Self-supervised mixing inversion: Learn to predict mixing parameters from the stereo bus, compare to professional parameter distributions

**Training data sources:**
- [Audio Mixing Inversion (2023)](https://www.mi-research.net/en/article/doi/10.1007/s11633-023-1441-9) — estimating mixing parameters from stereo audio
- Cambridge multitrack datasets
- Splice/Loopcloud sample packs (pre/post-processing versions)

**Feasibility:** MEDIUM-HIGH. The key challenge is obtaining paired production-stage data at scale. The approach is architecturally straightforward.

---

### 6.4 Physiological Signals (EEG/GSR) as Ground Truth

**Concept:** Use neural and autonomic responses to music as the ultimate ground truth for quality/engagement, bypassing cognitive biases in self-report ratings.

**Current research:**
- EEG + GSR multimodal approaches achieve >90% emotion classification accuracy
- Temporal convolutional attention networks on EEG achieve strong music emotion recognition ([Frontiers, Mar 2024](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2024.1324897/full))
- Alpha power suppression (8-12 Hz) correlates with musical engagement
- GSR (galvanic skin response) indicates emotional arousal; chills/frisson responses correlate with perceived musical quality

**Architecture:**
1. Collect EEG/GSR data from listeners experiencing generated vs. professional music
2. Train a predictor from audio features to predicted physiological response
3. Use predicted "neural engagement score" as a reward component

**Advantages:**
- Bypasses the "60% annotator agreement" problem — physiological responses are objective
- Captures unconscious quality perception that listeners can't articulate
- Rich temporal signal (ms resolution) provides dense reward

**Challenges:**
- Small-scale data collection (expensive equipment, controlled environments)
- Individual variation is enormous — need many subjects
- Emotion != quality (exciting low-quality music exists)
- Ethical considerations of optimizing for neural engagement

**Feasibility:** LOW (short-term), MEDIUM (long-term). Best used to validate and calibrate other reward models rather than as a primary reward signal. Consumer-grade EEG (Muse, OpenBCI) could scale data collection.

---

### 6.5 Genre-Conditional Rewards

**Concept:** Different genres have fundamentally different quality criteria. A lo-fi hip-hop track should be evaluated differently from an orchestral piece.

**Architecture:**
```
R(audio, genre) = R_base(audio) + R_genre_specific(audio | genre_embedding)
```

**Genre-specific quality axes:**
- **Classical:** Instrument separation, dynamic range, orchestral balance
- **Electronic/EDM:** Bass weight, stereo width, sidechain dynamics
- **Lo-fi:** Appropriate vinyl noise, tape saturation, warmth
- **Jazz:** Swing feel, improvisational coherence, ensemble interaction
- **Metal:** Guitar tone quality, blast beat clarity, vocal intelligibility

**Implementation:**
- Genre embedding from CLAP or genre classifier
- Conditional reward model with genre as auxiliary input
- Training data balanced across genres (CMI-Pref covers diverse genres)
- Separate calibration curves per genre

**Challenge from literature:** "Models trained on common datasets struggle to generate low-resource genres, while evaluation metrics tailored to Western styles may fail to assess diverse musical characteristics." ([Survey on Evaluation Metrics, 2025](https://arxiv.org/html/2509.00051v1))

**Feasibility:** HIGH. Genre conditioning is straightforward architecturally. The main effort is curating genre-balanced training data and establishing per-genre quality baselines.

---

### 6.6 Production-Aware Reward via Mixing Console Simulation

**Concept:** Rather than evaluating the final audio, evaluate whether the generated audio exhibits properties consistent with having gone through a professional mixing pipeline.

**Architecture:** Train a model to detect whether audio has been:
- EQ'd (spectral smoothness patterns)
- Compressed (dynamic range characteristics)
- Reverbed (early reflections, tail characteristics)
- Mastered (LUFS compliance, stereo correlation, crest factor)

**Reward:** Higher score if the audio exhibits "post-production signatures" matching the target genre's production norms.

---

### 6.7 Ensemble of Specialized Micro-Judges

**Concept:** Instead of one monolithic reward model, train a panel of 10-20 small, specialized judges:
- Judge A: "Are the drums realistic?"
- Judge B: "Is the bass frequency content appropriate?"
- Judge C: "Are there any audible clicks or pops?"
- Judge D: "Does this sound like a professional mix?"
- ...

**Advantage:** Each micro-judge can be trained on focused datasets with higher reliability. Ensemble provides calibrated uncertainty (disagreement = uncertain reward -> higher exploration bonus). Individual judges can be updated/replaced independently.

---

## 7. Honest Weaknesses

### 7.1 Goodhart's Law: The Central Problem

**"When a measure becomes a target, it ceases to be a good measure."**

Every metric we've discussed will be gamed by RL:

| Metric | How It Gets Gamed | Resulting Failure |
|--------|-------------------|-------------------|
| FAD | Generator produces "average" music matching reference distribution | Bland, generic output |
| CLAPScore | Outputs audio that triggers keyword associations | Sounds like the text description but isn't musical |
| MAA-PQ | Maximizes spectral clarity at expense of musicality | Clean but lifeless audio |
| MAA-CE | Exploits engagement heuristics | Gimmicky, attention-grabbing but shallow |
| Discriminator | Finds discriminator blind spots | Adversarial examples that fool discriminator |
| MR-STFT | Minimizes spectral distance without musical logic | Spectrally correct noise |

**Evidence from SMART:** Over-optimization of MAA rewards "dramatically reduces diversity of model outputs." The model finds a narrow mode of audio that scores well but is musically monotonous.

**Evidence from MusicRL:** "Text adherence and quality only account for a part of [human preferences], underscoring the prevalence of subjectivity in musical appreciation." Even with 300k human preference labels, the resulting reward model captures only partial quality.

---

### 7.2 Metric-Human Correlation: How Bad Is It?

**Devastating findings from recent benchmarks:**

- **FAD correlates at tau=0.14 with human preferences** on MusicPrefs — barely above random
- **CLAPScore has low correlation with human subjective evaluation** — Human-CLAP needed a dedicated fix
- **"Widely used objective metrics, such as CLAP-score, FAD, and KLD, often align poorly with human preferences, which makes the conclusions of prior studies that rely on these measures questionable"** — [Survey on Evaluation Metrics, 2025](https://arxiv.org/html/2509.00051v1)
- **Music achieves only 60% annotator agreement** — the ground truth itself is noisy
- Best achievable correlation (MAD): tau=0.62 — still 38% unexplained variance

**What correlates best with "sounds professional"?** No single metric. The SongEval five-dimensional decomposition plus MAA Production Quality come closest, but even expert-rated quality is culture- and genre-dependent.

---

### 7.3 Is Reward Modeling Fundamentally Flawed for Music?

**Arguments for "yes":**
1. **Music quality is irreducibly multidimensional.** Compressing it to a scalar reward loses critical information. A piece can have excellent production but poor composition, or vice versa.
2. **Quality is context-dependent.** The same audio clip sounds different depending on what precedes it (contrast effects, expectation violation).
3. **Creativity and quality are in tension.** RL optimizes for "what scores high," but great music often violates expectations. Reward optimization systematically selects against novelty.
4. **The reference distribution is a moving target.** Musical taste evolves; today's quality standard is tomorrow's cliche.
5. **Long-range coherence is not capturable in 10-second windows.** No current reward model can evaluate whether a 3-minute composition has satisfying structure.

**Arguments for "it can work well enough":**
1. **Production quality IS measurable.** "Does this sound like a professional recording?" is less subjective than "is this good music?" MIDIForge should focus on production quality rather than artistic merit.
2. **Multi-reward decomposition helps.** Instead of one scalar, reward on 5+ dimensions — Goodhart hits each less hard.
3. **Diversity constraints bound the damage.** KL regularization + diversity bonuses + discriminators prevent the worst failure modes.
4. **Iterative human-in-the-loop.** Use RL to get 80% of the way, then human evaluation to catch the remaining failure modes.
5. **Genre conditioning reduces the problem space.** Don't try to model "universal quality" — model "quality for this genre."

---

### 7.4 Recommended Mitigation Strategy

1. **Never use a single reward signal.** Always combine 4+ reward dimensions with explicit diversity preservation.
2. **Build circuit breakers:** Hard constraints that override the reward (e.g., artifact detector veto, minimum diversity threshold, maximum repetition limit).
3. **Monitor reward-quality divergence:** Periodically run human evaluation and check that reward model scores still correlate. Retrain reward model when correlation drops.
4. **Accept imperfection:** RL reward should target production quality (measurable) and leave compositional quality to the base model + prompting. Don't try to reward-hack your way to creativity.
5. **Embrace multi-stage evaluation:** Use cheap automated metrics for high-throughput filtering, expensive human/LLM evaluation for final quality gates.

---

## Appendix: Recommended Reward Stack for MIDIForge v1

### Tier 1: Always-On Rewards (every training step)
| Component | Model | Weight | Purpose |
|-----------|-------|--------|---------|
| Production Quality | MAA-PQ (windowed, aggregated) | 0.25 | Technical audio quality |
| Text Alignment | Human-CLAP | 0.20 | Prompt adherence |
| Artifact Gate | Custom MR-STFT anomaly detector | -1.0 (veto) | Kill obviously broken audio |
| KL Penalty | D_KL(pi \|\| pi_ref) | 0.15 | Diversity preservation |

### Tier 2: Periodic Rewards (every N steps or on checkpoints)
| Component | Model | Weight | Purpose |
|-----------|-------|--------|---------|
| Temporal Coherence | SongEval-trained coherence model | 0.15 | Long-range structure |
| Instrument Realism | Per-instrument discriminator | 0.10 | Timbre authenticity |
| Semantic Consistency | Self-supervised repr. similarity | 0.10 | Rhythmic/harmonic logic |
| Diversity Bonus | Output entropy over batch | 0.05 | Prevent mode collapse |

### Tier 3: Validation Oracles (for checkpoint selection)
| Component | Tool | Purpose |
|-----------|------|---------|
| MAD | MAD metric on reference corpus | Distribution-level quality |
| Human Pairwise | Active-learned expert panel | Ground truth calibration |
| LLM Judge | GPT-4o/Gemini 2.5 | Holistic quality assessment |
| CMI-RewardBench | CMI-RM toolkit | Standardized benchmark |

---

## Key References

### Metrics & Evaluation
- [Kilgour et al., 2018 — FAD](https://arxiv.org/abs/1812.08466)
- [Huang et al., 2025 — MAD & MusicPrefs](https://arxiv.org/abs/2503.16669)
- [LAION-AI/CLAP](https://github.com/LAION-AI/CLAP)
- [Human-CLAP, 2025](https://arxiv.org/abs/2506.23553)
- [Steinmetz, auraloss](https://github.com/csteinmetz1/auraloss)
- [Google ViSQOL](https://github.com/google/visqol)
- [Survey on Evaluation Metrics for Music Generation, 2025](https://arxiv.org/abs/2509.00051)
- [Survey on Evaluation of Generative Models in Music, 2025](https://dl.acm.org/doi/10.1145/3769106)
- [Benchmarking Music Generation Models and Metrics, 2025](https://arxiv.org/abs/2506.19085)

### Learned Models
- [Meta Audiobox Aesthetics, 2025](https://arxiv.org/abs/2502.05139) | [Code](https://github.com/facebookresearch/audiobox-aesthetics)
- [SMART, 2025](https://arxiv.org/abs/2504.16839)
- [CMI-RewardBench, 2026](https://arxiv.org/abs/2603.00610) | [Code](https://github.com/Haiwen-Xia/CMI-RewardBench)
- [SongEval, 2025](https://arxiv.org/abs/2505.10793) | [Dataset](https://huggingface.co/datasets/ASLP-lab/SongEval)
- [MR-FlowDPO, 2025](https://arxiv.org/abs/2512.10264) | [Code](https://github.com/lonzi/mrflow_dpo)
- [MusicEval, 2025](https://arxiv.org/abs/2501.10811) | [Dataset](https://huggingface.co/datasets/BAAI/MusicEval)

### RL for Music
- [MusicRL (Google DeepMind), 2024](https://arxiv.org/abs/2402.04229)
- [GAPT, 2025](https://arxiv.org/html/2511.17879)
- [Aligning Generative Music AI with Human Preferences, 2025](https://arxiv.org/html/2511.15038v1)
- [Preference-Based Learning in Audio, 2025](https://arxiv.org/abs/2511.13936)
- [From Aesthetics to Human Preferences, 2025](https://arxiv.org/html/2504.21815v1)

### Reward Hacking & Goodhart's Law
- [Goodhart's Law in RL (ICLR 2024)](https://proceedings.iclr.cc/paper_files/paper/2024/file/6ad68a54eaa8f9bf6ac698b02ec05048-Paper-Conference.pdf)
- [Catastrophic Goodhart](https://openreview.net/forum?id=UXuBzWoZGK)
- [Reward Shaping to Mitigate Reward Hacking, 2025](https://arxiv.org/html/2502.18770v1)
- [Reward Hacking in RL (Lilian Weng), 2024](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/)

### Audio Synthesis & Artifacts
- [Aliasing-Free Neural Audio Synthesis, 2025](https://arxiv.org/html/2512.20211)
- [Audio Mixing Inversion, 2023](https://www.mi-research.net/en/article/doi/10.1007/s11633-023-1441-9)
- [webMUSHRA](https://openresearchsoftware.metajnl.com/articles/10.5334/jors.187)

### Multimodal LLM Judges
- [Evaluating MLLMs on Core Music Perception Tasks, 2025](https://arxiv.org/html/2510.22455)
- [AudioJudge, 2025](https://arxiv.org/pdf/2507.12705)
- [AHELM: Holistic Evaluation of Audio-Language Models, 2025](https://arxiv.org/pdf/2508.21376)

### Physiological Signals
- [Music Emotion Recognition via EEG, 2024](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2024.1324897/full)
- [EEG-Based Emotion Recognition Survey, 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11940461/)
