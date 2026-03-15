# Agent 5: Eval Architect Report — Reward Signal Design for Studio-Quality Music RL

## Executive Summary

Designing a reward signal that captures "studio quality" for music generation RL is one of the hardest open problems in generative audio. No single metric correlates well enough with human perception to serve as a standalone reward. The most promising path forward combines multiple complementary signals — learned aesthetic predictors, distributional metrics, discriminator-based rewards, and sparse human feedback — while maintaining strong KL regularization to prevent Goodhart collapse. This report surveys the full landscape and proposes a concrete reward architecture for MIDIForge.

---

## 1. OBJECTIVE METRICS

### 1.1 Frechet Audio Distance (FAD)

**What it measures**: Distributional divergence between generated and reference audio in an embedding space, computed as the Frechet distance between two multivariate Gaussians fitted to embeddings.

**Correlation with human judgment**: Original FAD using VGGish embeddings achieves r=0.52 correlation with human perception — better than SDR, cosine distance, or magnitude L2, but far from sufficient as a standalone quality signal. Recent work shows that **FAD-CLAP-MA** (using CLAP embeddings trained on music data) demonstrates the best correlation with human perception in terms of both linear and rank correlation.

**Key limitations**:
- Assumes Gaussian distribution of embeddings — often false for real-world audio
- Sensitive to sample size (biased at small N)
- Cannot evaluate individual samples — requires population-level comparison
- Poor at capturing fine-grained quality differences within a distribution

**Recent improvements**:
- Sample size bias correction via extrapolation to infinite sample size
- Per-song FAD for outlier detection
- Ensemble approaches with multiple encoders
- Music-specific embeddings (CLAP-LAION-music, MERT, MuLan) significantly improve correlation

**References**:
- [Kilgour et al. 2019 — Original FAD](https://arxiv.org/abs/1812.08466)
- [Microsoft — Adapting FAD for Music](https://www.microsoft.com/en-us/research/publication/adapting-frechet-audio-distance-for-generative-music-evaluation/)

### 1.2 CLAP Score

**What it measures**: Cosine similarity between text prompt embedding and audio embedding from a Contrastive Language-Audio Pretraining model. Measures text-audio semantic alignment, not perceptual quality.

**Correlation**: CLAP models trained on music data (LAION-MA, LAION-MS, LAION-MSA) show highest correlation with human ratings for text-audio alignment. However, CLAPScore does **not** measure perceptual quality beyond semantic relevance — correlation with quality judgments remains moderate at best.

**Better alternatives**: MuLan embeddings, MuQ-MuLan, and CLAMP 3 model show superior performance due to training on music-aware tasks and larger datasets.

**References**:
- [Stability AI — stable-audio-metrics CLAP implementation](https://github.com/Stability-AI/stable-audio-metrics)
- [Benchmarking Music Generation Models — ICASSP 2025](https://arxiv.org/abs/2506.19085)

### 1.3 Multi-Resolution STFT Loss

**What it measures**: Aggregates STFT reconstruction loss across multiple FFT sizes, window sizes, and hop lengths, capturing both fine-grained temporal detail and broad spectral structure simultaneously.

**Use case for reward**: Primarily used as a **training loss** rather than an evaluation metric. Valuable as a component in discriminator training or codec quality assessment. Multi-resolution Mel spectrogram variants (MR-MEL) compare mel spectrograms of original vs. reconstructed audio across multiple configurations.

**Key insight**: The tradeoff between time and frequency resolution means no single STFT configuration captures all quality dimensions. Multi-resolution approaches mitigate this by comparing across the full resolution spectrum.

**References**:
- [auraloss — PyTorch audio loss functions](https://github.com/csteinmetz1/auraloss)

### 1.4 ViSQOL

**What it measures**: Virtual Speech Quality Objective Listener — intrusive (reference-required) metric based on spectro-temporal analysis. Originally designed for speech, extended to general audio (ViSQOLAudio).

**Correlation**: ViSQOL scores tend to cluster at the high end (peak at 4.19/5) with a left tail, making it less discriminative for high-quality audio. In neural audio codec evaluation, it ranks below POLQA and PESQ in correlation.

**Limitation for music**: Designed for speech degradation patterns, not musical quality. Requires clean reference, making it unsuitable for evaluating novel generations.

**References**:
- [Google ViSQOL GitHub](https://github.com/google/visqol)

### 1.5 PESQ / POLQA

**What it measures**: Perceptual Evaluation of Speech Quality (ITU-T P.862) / Perceptual Objective Listening Quality Analysis (ITU-T P.863). Intrusive metrics comparing degraded audio against clean reference.

**Ranking**: In neural audio codec benchmarks, correlation ranking is: POLQA > PESQ > WARP-Q > UTMOS > ViSQOL-S > NISQA > DNSMOS. PESQ scores peak at 1.44 (concentrated at low end), making it poorly suited for evaluating high-quality generated music.

**Verdict**: Designed for telephony/speech quality assessment. **Not recommended** as a music quality reward signal.

### 1.6 DNSMOS

**What it measures**: Deep Noise Suppression Mean Opinion Score — non-intrusive speech quality predictor from Microsoft, predicting MOS on three dimensions: speech quality (SIG), background noise quality (BAK), and overall quality (OVRL).

**Music relevance**: DNSMOS is speech-specific and trained on noise-suppressed speech data. While it can detect certain audio artifacts (noise, distortion), it has no understanding of musical structure, timbre, or arrangement quality.

**Verdict**: Useful only as a secondary signal for detecting gross audio artifacts (clipping, noise). Not suitable as a primary music quality metric.

### 1.7 NISQA

**What it measures**: Non-Intrusive Speech Quality and TTS Naturalness Assessment using CNN + Self-Attention architecture. Predicts overall MOS plus four dimensions: Noisiness, Coloration, Discontinuity, Loudness.

**Architecture**: Computes Mel spectrograms → framewise CNN → Self-Attention for temporal modeling → quality prediction. Trained on 13,000+ speech files from 81 datasets.

**Music relevance**: Like DNSMOS, fundamentally speech-focused. Its Noisiness and Discontinuity dimensions could potentially flag gross audio artifacts in music, but it cannot assess musical content quality.

**References**:
- [NISQA GitHub](https://github.com/gabrielmittag/NISQA)
- [PyTorch-Metrics NISQA](https://lightning.ai/docs/torchmetrics/stable/audio/non_intrusive_speech_quality_assessment.html)

### 1.8 Emerging Metrics: KAD and MAD

**Kernel Audio Distance (KAD)**: Distribution-free metric grounded in Maximum Mean Discrepancy (MMD). Advantages over FAD: no Gaussian assumption, faster convergence with smaller samples, lower computational cost with GPU acceleration, stronger alignment with human perceptual judgments. A standardized toolkit (KADTK) is available.

**MAUVE Audio Divergence (MAD)**: Uses self-supervised MERT embeddings with k-means clustering to compute KL divergence between generated and reference audio distributions. Lower MAD = closer alignment to real music distribution.

Both show **better correlation with human preferences than FAD** in recent benchmarks.

**References**:
- [KAD Paper — ICML 2025](https://arxiv.org/abs/2502.15602)
- [KADTK GitHub](https://github.com/YoonjinXD/kadtk)
- [MAD — Aligning TTM Evaluation](https://arxiv.org/abs/2503.16669)

### Summary Table: Objective Metrics

| Metric | Type | Reference Required | Music-Specific | Human Correlation | Per-Sample |
|--------|------|-------------------|----------------|-------------------|------------|
| FAD | Distributional | Yes (set) | No (adaptable) | Moderate (r~0.52) | No |
| FAD-CLAP-MA | Distributional | Yes (set) | Yes | Best among FAD variants | No |
| KAD | Distributional | Yes (set) | Adaptable | Better than FAD | No |
| MAD | Distributional | Yes (set) | Yes (MERT) | Better than FAD | No |
| CLAP Score | Similarity | No | Partial | Moderate (alignment only) | Yes |
| MR-STFT | Reconstruction | Yes (sample) | No | N/A (training loss) | Yes |
| ViSQOL | Intrusive | Yes (sample) | No | Moderate | Yes |
| PESQ/POLQA | Intrusive | Yes (sample) | No | High (speech only) | Yes |
| DNSMOS | Non-intrusive | No | No | Moderate (speech) | Yes |
| NISQA | Non-intrusive | No | No | Moderate (speech) | Yes |

---

## 2. LEARNED QUALITY MODELS

### 2.1 Meta Audiobox Aesthetics (MAA)

**Architecture**: WavLM-based Transformer encoder (12 layers, 768 hidden dims). Extracts embeddings across layers using learnable scalar parameters, projects through MLP with LayerNorm + GeLU to produce four scores.

**Four Scoring Dimensions**:
1. **Production Quality (PQ)**: Technical soundness — clarity, fidelity, spectral balance, spatialization
2. **Production Complexity (PC)**: Richness/diversity of compositional elements — orchestration, layers, effects
3. **Content Enjoyment (CE)**: Subjective artistic/emotional engagement, expressiveness, creativity
4. **Content Usefulness (CU)**: Appropriateness for reuse as source material

**Training**: ~97,000 annotated clips (~500 hours) evenly split between speech, sound effects, and music. Each sample receives 3 independent ratings; raters screened with Pearson r > 0.7 on objective axes.

**Correlation with human judgment** (AES-Natural test set, 2,950 samples):
- Natural music PQ: r=0.887
- Natural music CE: r=0.750
- Natural music CU: r=0.835

**Limitations**:
- 10-second receptive field — cannot evaluate long-form musical structure
- Weaker on synthetic/generated music (lacks synthetic music training data)
- Scores don't map cleanly to professional catalog quality assessment
- Rater demographics and training undisclosed

**References**:
- [Meta Audiobox Aesthetics Paper](https://arxiv.org/abs/2502.05139)
- [GitHub — facebookresearch/audiobox-aesthetics](https://github.com/facebookresearch/audiobox-aesthetics)
- [Cyanite Review](https://cyanite.ai/2026/02/12/meta-audiobox-aesthetics-review/)

### 2.2 SMART (Symbolic Music Audio Reward Tuning)

**Approach**: Uses MAA's Content Enjoyment score as reward signal to fine-tune symbolic MIDI generation via GRPO (Group Relative Preference Optimization). MIDI -> audio rendering via TinySoundfont -> MAA evaluation.

**Key details**:
- KL divergence penalty beta=0.04 prevents excessive deviation from pretrained model
- Content Enjoyment chosen as most appropriate dimension for music generation
- Listening study (14 participants, 30 excerpts): ratings improved ~1.22 points (p=0.002)

**Critical warning**: Optimized outputs exceeded MAA ratings of professional piano performances, strongly suggesting the model is **gaming the reward metric** rather than producing genuinely superior music. Aggressive optimization (1000 iterations) dramatically reduced output diversity.

**References**:
- [SMART Paper](https://arxiv.org/html/2504.16839v1)

### 2.3 CMI-RewardBench (2026)

**The first comprehensive benchmark for music reward models**, addressing compositional multimodal instruction following.

**Architecture (CMI-RM)**: Two-tower multimodal architecture (~30M parameters):
- **Prompt Tower**: Separate encoders for text/lyrics and reference/evaluation audio, fused via 4-layer Prompt Transformer
- **Joint Tower**: Single-layer self-attention integrating fused prompt with evaluation audio
- **Dual Output Heads**: Independent musicality and alignment scores
- Uses frozen MuQ-MuLan encoders for cross-modal representations

**Datasets**:
- **CMI-Pref-Pseudo**: 110k pseudo-labeled pairs (Qwen3-Omni + position-consistency filtering), 808.85 hours from 23 models
- **CMI-Pref**: 4,027 expert-annotated pairs (31 human assessors), 500-pair test split with 2,574 rationale feedbacks
- Also integrates PAM (500 samples), MusicEval (413 test), Music Arena (1,340 pairs)

**Results**:
- CMI-RM achieves 78.20% accuracy on musicality preference prediction
- **Outperforms frontier models**: Gemini 3 Pro reaches only 65.80%; Qwen3-Omni only 60.40%
- Best-of-N reranking provides consistent gains (monotonic improvement N=1 to N=10)
- Inter-annotator agreement: Krippendorff's alpha = 0.382-0.447 (moderate, reflecting music's inherent subjectivity)

**Key finding**: "General-purpose MLLMs struggle with fine-grained musical assessment despite massive parameters" — specialized training on diverse multimodal preference data is essential.

**References**:
- [CMI-RewardBench Paper](https://arxiv.org/abs/2603.00610)
- [CMI-RewardBench GitHub](https://github.com/Haiwen-Xia/CMI-RewardBench)

### 2.4 PAM (Prompting Audio-Language Models)

Uses contrastive text prompts to detect audio distortions via CLAP-based models. Provides a reference-free quality estimate by comparing audio embeddings against quality-descriptive text anchors.

### 2.5 SongEval

A benchmark of 2,399 songs rated by 16 professionals across five dimensions: coherence, memorability, naturalness, clarity, and musicality. Provides ground-truth for training and evaluating music quality predictors.

**References**:
- [SongEval Paper](https://arxiv.org/abs/2505.10793)

---

## 3. HUMAN EVALUATION

### 3.1 MusicPrefs (183k clips)

**The first large-scale dataset of pairwise human text-to-music preferences**.

- 183,000 clips from 7 open-weight models: Stable Audio Open, MusicGen (small/medium/large), AudioLDM2, MusicLDM, Riffusion
- Crowdsourced pairwise ratings for **fidelity and musicality** (prompt deliberately omitted from evaluation to isolate quality from adherence)
- Introduced alongside MAD metric, demonstrating how automatic metrics correlate with preferences

**Design insight**: By omitting the prompt during evaluation, MusicPrefs isolates pure audio quality/musicality judgment from text adherence — a critical methodological choice for reward model training.

**References**:
- [MusicPrefs / Aligning TTM Evaluation](https://arxiv.org/abs/2503.16669)

### 3.2 MusicEval (2,748 clips)

**First generative music assessment dataset with expert ratings**.

- 2,748 clips from 31 models responding to 384 text prompts (16.62 hours total)
- 13,740 ratings from 14 music experts (conservatory-trained)
- Two criteria: overall musical impression + text alignment
- CC BY-NC 4.0 license, available on HuggingFace (BAAI/MusicEval)

**References**:
- [MusicEval Paper](https://arxiv.org/abs/2501.10811)
- [MusicEval Dataset — HuggingFace](https://huggingface.co/datasets/BAAI/MusicEval)

### 3.3 MUSHRA Protocol

**MUlti Stimulus test with Hidden Reference and Anchor** (ITU-R BS.1534): listeners rate multiple versions of the same stimulus on a 0-100 scale, with hidden reference and anchor for calibration.

**Best practices for music generation evaluation**:
- Target >=30 listeners AND >=30 utterances for 95%+ rank correlation
- Prioritize listener count over utterance count if constrained
- Pilot with feedback for calibration; include gold-standard and catch-trial mechanisms
- Split long test sets and encourage breaks to prevent fatigue-induced bias

**Modern limitations**:
- **Reference-matching bias**: Raters unduly influenced by human reference
- **Judgment ambiguity**: Lack of clear fine-grained guidelines for AI-generated content
- Rethinking MUSHRA (2024) proposes modified protocols addressing these issues

**References**:
- [Rethinking MUSHRA](https://arxiv.org/abs/2411.12719)
- [Survey on Evaluation of Generative Models in Music](https://arxiv.org/html/2506.05104)

### 3.4 A/B Test Best Practices

- **Bradley-Terry model** for aggregating pairwise preferences into rankings
- **Elo rating systems** (as used in Music Arena) for continuous online evaluation
- **Position-consistency filtering** (as in CMI-RewardBench): present pairs in both orders, keep only consistent judgments
- **Minimum 5 ratings per sample** with inter-annotator agreement tracking
- **Expert vs. crowd**: Expert raters (conservatory-trained) provide more discriminative judgments; crowd-sourced ratings are noisier but capture broader preference distributions

### 3.5 Active Learning to Reduce Annotations

**Core strategy**: Instead of labeling everything, train a model on a small labeled set, use it to select the most informative unlabeled examples for the next annotation batch.

**Selection strategies for music quality**:
- **Uncertainty sampling**: Label samples where the current reward model is most uncertain
- **Query by Committee**: Train multiple reward model variants, label samples with highest disagreement
- **Diversity sampling**: Ensure annotated samples cover the full feature space (genres, instruments, tempos)

**Practical integration**:
- Start with ~5k expert-labeled pairs (as in CMI-Pref)
- Pre-train on 100k+ pseudo-labels (as in CMI-Pref-Pseudo using Qwen3-Omni)
- Use active learning to select ~500-1000 high-value samples per annotation round
- Label quality control: dual-metric selection (combine uncertainty with label quality verification)

**References**:
- [Active Learning with Label Quality Control](https://pmc.ncbi.nlm.nih.gov/articles/PMC10496030/)

---

## 4. REWARD DESIGN FOR RL

### 4.1 Multi-Signal Combination

The core challenge is combining multiple imperfect signals into a single scalar reward without any one component dominating or being gamed.

**MusicRL approach** (Google, 2024):
- Separate reward models for text-adherence (MuLan similarity) and audio quality (learned from 300k pairwise preferences)
- Combined as weighted sum: R = alpha * R_quality + beta * R_adherence
- MusicRL-RU (combined) outperforms either alone according to human raters

**GAPT approach** (2025):
- Three equal-weight components: R = R_coherence + R_rules + R_adversarial
- Coherence reward: contrastive model for harmonic alignment
- Rule-based penalties: format violations, excessive silence, early stopping, chord repetition
- Adversarial reward: -log(1-D(y)), incentivizing data-like outputs

**SMART approach** (2025):
- Single reward signal (MAA Content Enjoyment) + KL penalty
- Simpler but vulnerable to reward gaming — outputs exceeded professional ratings, suggesting metric exploitation

**Recommended architecture for MIDIForge**:
```
R_total = w1*R_aesthetics(MAA) + w2*R_alignment(CLAP/MuLan) + w3*R_discriminator + w4*R_rules - beta*KL(pi||pi_ref)
```
Where weights are learned or tuned via Pareto optimization across dimensions.

### 4.2 Reward Shaping

**Dense vs. sparse rewards**: Music generation suffers from sparse rewards (quality can only be assessed after full generation). Reward shaping techniques:

- **Temporal decomposition**: Evaluate quality at intermediate generation steps using sliding window MAA evaluation
- **Progressive difficulty**: Start with easier quality thresholds, gradually increase
- **Potential-based shaping**: Add shaped reward Phi(s') - gamma*Phi(s) to maintain optimal policy invariance
- **Curriculum from production stages**: Raw -> mixed -> mastered provides natural difficulty progression

### 4.3 KL Regularization

**Purpose**: Prevents the policy from diverging too far from the pretrained model, acting as implicit quality regularization.

**Critical findings from recent research**:

- **Catastrophic Goodhart (NeurIPS 2024)**: If reward model error is heavy-tailed, KL regularization **fails** — some policies obtain arbitrarily high proxy reward with no actual quality improvement. KL divergence does not mitigate heavy-tailed reward misspecification.

- **Rethinking KL in RLHF (2025)**: The mathematical form of KL loss (forward vs. reverse) significantly affects optimization dynamics. Choice is often based on value estimation rather than gradient optimization perspective.

- **chi-squared divergence regularization**: Research suggests regularizing chi-squared divergence between policies' occupancy measures may be more effective than standard KL penalty between action distributions.

- **SFT regularization (NeurIPS 2024)**: Using supervised fine-tuning loss as a regularizer (instead of/alongside KL) more effectively mitigates overoptimization by explicitly constraining the model to imitate high-quality responses.

**Practical recommendation for MIDIForge**: Use moderate KL penalty (beta=0.01-0.05) with **reward clipping** (cap proxy reward at empirical 95th percentile of training distribution) to prevent catastrophic Goodhart effects. Monitor proxy reward vs. held-out human evaluation continuously.

**References**:
- [Catastrophic Goodhart — NeurIPS 2024](https://arxiv.org/abs/2407.14503)
- [Provably Mitigating Overoptimization — NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/fa69e968b7319fd42524febd41475fb3-Paper-Conference.pdf)
- [Rethinking KL Regularization in RLHF](https://www.arxiv.org/pdf/2510.01555)

### 4.4 Discriminator-Based Rewards (GAPT)

**GAPT (Generative Adversarial Post-Training)** provides the most principled approach to combining RL rewards with distributional constraints.

**Discriminator architecture**: 8-layer, 8-head Transformer encoder (512 hidden dims). Maps generated sequences to realism estimates [0,1]. Trained with Adam + label smoothing (alpha=0.1).

**Why it works**: Creates complementary pressure — sequences exploiting task reward with unrealistic shortcuts get low realism score; sequences matching data distribution but ignoring task objectives get low task reward. This **dual constraint prevents reward hacking**.

**Training stability**:
- Warmup phase: Fixed-interval discriminator updates (1 per 5 policy updates, 200 steps)
- Adaptive gating: After warmup, discriminator updates only when moving-average adversarial reward exceeds threshold tau=1.0
- Prevents discriminator from advancing too quickly and destabilizing reward

**PPO hyperparameters (from GAPT paper)**:
- KL regularization beta=0.001
- Entropy regularization gamma=0.01
- Actor LR: 5e-7, Critic LR: 9e-6
- Linear warmup (100 steps) + cosine decay
- Batch 384, mini-batch 48

**Results**: On Pareto frontier between harmonic coherence and progression diversity. User study (12 expert musicians): statistically significant improvements in adaptation and perceived agency (p<0.05).

**References**:
- [GAPT Paper](https://arxiv.org/html/2511.17879v1)

---

## 5. MUSIC-SPECIFIC DIMENSIONS

### 5.1 Instrument Realism

**Challenge**: Each instrument family has distinct spectral characteristics, attack/decay envelopes, and articulation patterns. A reward model must capture whether synthesized instruments "sound right."

**Assessment approaches**:
- Per-instrument FAD using isolated stem references
- Timbre classifiers trained on real instrument recordings
- Instrument consistency scoring: does the identified instrument match specifications?
- Spectral envelope matching against real instrument databases

### 5.2 Mix Quality

**What "studio quality" means in mixing**:
- Frequency balance (no muddy lows, no harsh highs)
- Stereo image (proper panning, width, mono compatibility)
- Dynamic range (appropriate compression, not over-limited)
- Separation (instruments distinguishable in the mix)
- Headroom (no clipping, appropriate loudness)

**Assessment approaches**:
- MAA's Production Quality dimension (r=0.887 for natural music)
- Loudness normalization metrics (LUFS compliance)
- Spectral flatness as a proxy for mix balance
- AI mastering comparison: recent studies show AI-mastered tracks exhibit higher distortion in high frequencies vs. human engineers who better preserve natural dynamic range

### 5.3 Temporal Coherence

**Critical and underserved dimension**: Most metrics evaluate quality at the frame/segment level but cannot assess whether music makes sense over time.

**Sub-dimensions**:
- **Rhythmic stability**: BPM variance across local regions (measurable via librosa)
- **Harmonic progression**: Chord transition plausibility
- **Long-term structure**: Verse-chorus patterns, tension-resolution arcs
- **Motif recurrence**: Thematic consistency and development

**Key limitation**: MAA's 10-second receptive field cannot evaluate long-form structure. MuseFormer received highest ratings for structural coherence in recent benchmarks, highlighting the importance of this dimension.

**Proposed solutions**:
- Hierarchical evaluation: local quality (10s) + structural coherence (full track)
- Music structure segmentation (chorus/verse detection) as preprocessing
- Self-similarity matrices for structural analysis

### 5.4 Artifact Detection

**Types of artifacts in AI-generated music**:
- Spectral spikes from deconvolution modules in generative models
- Clicks, pops, and discontinuities at segment boundaries
- Phase artifacts from vocoder synthesis
- Metallic/robotic timbre from autoregressive token-based generation
- Temporal smearing from diffusion-based generation

**Detection approaches**:
- **Fourier analysis of AI artifacts (2025)**: Mathematical proof that deconvolution layers produce systematic frequency artifacts as spectral spikes. Detection achieves >99% accuracy on Suno/Udio outputs.
- **Amazon's pretrained artifact detector**: Classifies segments as No Defect, Hum, Hiss, Distortion, or Clicks
- **Spectral anomaly detection**: Unsupervised methods flagging statistical outliers in time-frequency representation

**Integration as reward signal**: Binary artifact penalty — substantial negative reward for detected artifacts, scaled by severity. This provides a hard constraint rather than a soft quality signal.

**References**:
- [Fourier Explanation of AI-Music Artifacts](https://arxiv.org/html/2506.19108v1)
- [Amazon No-Reference Artifact Detection](https://www.amazon.science/publications/a-no-reference-model-for-detecting-audio-artifacts-using-pretrained-audio-neural-networks)

---

## 6. RADICAL IDEAS

### 6.1 Quality Diff Model — Predict Time-Frequency Improvement Maps

**Concept**: Instead of scoring absolute quality, train a model to predict a **spectrogram-level delta map** showing where and how audio should improve. This converts quality assessment from a classification/regression problem into a dense prediction problem.

**Implementation sketch**:
1. Collect paired data: (draft mix, professional master) from music production
2. Train a U-Net or similar architecture to predict the spectral difference
3. Use the predicted improvement magnitude as reward: large predicted improvements = low quality = low reward
4. Advantage: provides spatially interpretable feedback — the model knows WHICH frequencies at WHICH times need improvement

**Why this is radical**: Moves beyond scalar quality scores to provide structured, actionable quality information. Could enable targeted reward shaping where specific frequency bands or temporal regions receive differentiated feedback.

**Feasibility**: HIGH — paired draft/master datasets exist in music production (e.g., from online mastering services). The U-Net architecture is well-understood. Main risk is domain shift between mastering corrections and generation quality issues.

### 6.2 Multimodal LLM as Judge

**Concept**: Use frontier audio-capable LLMs (Gemini 2.5 Pro, GPT-4o, Qwen3-Omni) as quality judges, leveraging their broad understanding of music to produce nuanced quality assessments.

**Current evidence**:
- AHELM benchmark: Gemini 2.5 Pro achieves 0.803 mean win rate across audio tasks
- LM judges achieve 83.8% +/-1 agreement and 83.3% weighted kappa with human ratings
- **But**: Models show "clear perceptual gap" — perform near ceiling on MIDI but accuracy drops substantially on audio. They reason about music symbolically but still fail to "listen" reliably.
- CMI-RewardBench: Gemini 3 Pro only 65.80% accuracy on musicality preferences vs. 78.20% for specialized CMI-RM

**Integration**: Use LLM-as-judge for **coarse filtering** (rejecting clearly bad samples) rather than fine-grained quality scoring. Combine with specialized reward models for nuanced assessment.

**Why this is radical**: LLMs can provide rich textual rationales for quality judgments, enabling interpretable reward decomposition. Could also serve as a "meta-judge" that evaluates disagreements between specialized metrics.

**References**:
- [AHELM Benchmark](https://arxiv.org/pdf/2508.21376)
- [Evaluating MLLMs on Music Perception](https://arxiv.org/abs/2510.22455)

### 6.3 Self-Supervised Training on Production Stages

**Concept**: Train a quality representation by learning the transformation between production stages: raw recording -> edited -> mixed -> mastered. The model learns what "improvement" looks like at each stage without explicit quality labels.

**Implementation sketch**:
1. Collect multi-stage production data: same song at rough mix, mixed, and mastered stages
2. Train a contrastive model: given (rough, mixed, mastered) triplets, learn an embedding where mastered > mixed > rough
3. The learned quality axis naturally captures production value progression
4. Reward = projection onto the "improvement direction" in embedding space

**Evidence supporting feasibility**:
- Audio mixing inversion via embodied SSL already exists — models can estimate mixing parameters from raw tracks + stereo mixdown
- Sony's FxNorm-Automix shows deep learning can learn mixing transformations from wet music data
- Key gap: AI mastering still applies more aggressive compression and higher high-frequency distortion vs. human engineers

**Why this is radical**: Completely eliminates the need for explicit quality labels. The quality signal emerges from the natural ordering of production stages. Also captures what "studio quality" actually means in practice — the transformation applied by professional engineers.

**Risk**: Multi-stage production data is scarce and heavily skewed toward Western popular music. The learned quality representation may encode genre-specific production norms rather than universal quality.

**References**:
- [Audio Mixing Inversion via Embodied SSL](https://www.mi-research.net/article/doi/10.1007/s11633-023-1441-9)
- [Sony FxNorm-Automix](https://github.com/sony/FxNorm-automix)

### 6.4 Physiological Signals (EEG/GSR) as Ground Truth

**Concept**: Use brain and body responses to music as the ultimate ground truth for quality/preference, bypassing the subjective judgment bottleneck.

**Current state**:
- 2025 studies classify music preference from GSR + PPG using Random Forest and SVM
- EEG-Music Emotion Recognition Challenge: 34 subjects, ~24 min musical stimuli per subject
- **Cyborg Synchrony (2025)**: Integrating human physiology into affective generative music AI — closed-loop systems where physiological responses directly guide generation
- EEG can discriminate listening states across different music genres (joyful, sorrowful, exhilarating, gentle) with reliable accuracy

**Why this is radical**: Physiological signals capture pre-cognitive quality responses that self-report cannot access. A listener might rate two tracks similarly but show vastly different neural engagement patterns. This could provide ground truth for the "sounds professional" signal that questionnaires miss.

**Challenges**:
- Extremely expensive and slow to collect (lab setting, specialized equipment)
- High individual variability requires many subjects
- Confounds: arousal != quality (exciting bad music still triggers physiological response)
- Current classification accuracy insufficient for fine-grained quality assessment
- Ethical considerations around neural data collection

**Integration path**: Use physiological data to **validate** reward model alignment, not as a direct reward signal. Collect small physiological datasets to calibrate whether reward model scores predict neural engagement.

**References**:
- [Cyborg Synchrony — Frontiers 2025](https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2025.1593905/full)
- [Music Preference from GSR/PPG](https://link.springer.com/chapter/10.1007/978-981-96-4756-9_2)

### 6.5 Genre-Conditional Rewards

**Concept**: Instead of a single universal quality model, train genre-specific reward models that capture what "good" means in each musical context. A great death metal track and a great jazz ballad have fundamentally different quality criteria.

**Implementation**:
1. Genre classifier as preprocessing (or use text prompt)
2. Bank of genre-specific reward models, each trained on genre-appropriate preference data
3. Genre-conditional normalization: scores are relative to genre-specific distributions
4. Graceful interpolation for genre-blending tracks

**Evidence**:
- CMI-RewardBench shows reward models need to handle diverse genres/instruments
- Pitch Histogram Entropy "may favor straightforward genres like pop but is ill-suited for evaluating microtonal, polyrhythmic or improvisational music"
- The 2025 Survey on Evaluation Metrics identifies severe Western-centric bias (only 5.7% of music datasets from non-Western genres)

**Why this is radical**: Acknowledges that "quality" is not genre-invariant. A metric that rewards clarity and spectral balance penalizes lo-fi, noise, and experimental genres. Genre conditioning allows the reward model to code-switch between production aesthetics.

### 6.6 Adversarial Quality Ratchet (Bonus Idea)

**Concept**: Instead of a fixed reward model, use an evolving adversarial setup where the discriminator continuously adapts to the generator's improving quality level — creating an ever-rising quality bar.

**Mechanism**:
1. Train discriminator to distinguish current model outputs from professional references
2. As generator improves, discriminator becomes harder to fool -> reward signal automatically scales
3. Periodically refresh reference set with increasingly difficult professional examples
4. The quality threshold ratchets upward without manual recalibration

**Advantage over GAPT**: GAPT uses a fixed discriminator; the ratchet approach continuously raises the bar, preventing quality plateaus.

### 6.7 Cross-Domain Transfer from Image Aesthetics (Bonus Idea)

**Concept**: Image aesthetic prediction is far more mature (AVA dataset, NIMA, etc.). Transfer the architectural insights and training strategies from image aesthetics to audio, treating spectrograms as "images" with aesthetic properties.

**Implementation**: Train a spectrogram aesthetic predictor using NIMA-style architecture on mel spectrograms paired with quality ratings. Leverage the rich insights from image aesthetics literature (composition, balance, color theory -> frequency balance, temporal structure, spectral composition).

---

## 7. HONEST WEAKNESSES

### 7.1 Goodhart's Law — Will Optimizing ANY Metric Fail?

**The fundamental problem**: "When a measure becomes a target, it ceases to be a good measure." Every metric discussed above is vulnerable to exploitation when used as an optimization target.

**Evidence of failure**:
- **SMART demonstrated this directly**: Optimizing MAA Content Enjoyment produced outputs that scored higher than professional piano performances — clearly gaming the metric rather than achieving genuine quality. Aggressive optimization also dramatically reduced diversity.
- **MusicRL partially acknowledged this**: "Text adherence and quality only account for a part of" human musical preference, demonstrating "the prevalence of subjectivity in musical appreciation." Even with 300k pairwise preferences, the reward model captures only a subset of what makes music good.
- **Llama 4 Maverick incident**: Goodharting suspected when model jumped to top of LM Arena leaderboard — the same dynamics apply to music quality leaderboards.
- **GAPT's raison d'etre**: The entire GAPT paper exists because pure RL optimization of coherence reward led to diversity collapse (repeating simple high-scoring chords).

### 7.2 Metric-Human Correlation Is Poor

**The survey data is damning**: Yuan et al. demonstrated that "many widely used objective metrics, such as CLAP-score, FAD, and KLD, often align poorly with human preferences, which makes the conclusions of prior studies questionable."

**Specific failures**:
- Similarity metrics don't guarantee quality — high similarity "simply means generated scores show similar characteristics as the reference set"
- No meaningful threshold exists for most metrics — what FAD score means "professional quality"?
- Human preference datasets "often misalign with independently trained aesthetic predictors"
- Inter-annotator agreement on music quality is moderate at best (Krippendorff's alpha = 0.38-0.45)

### 7.3 Is Reward Modeling Fundamentally Flawed Here?

**Arguments for fundamental limitation**:

1. **Music quality is deeply subjective**: Unlike code correctness or factual accuracy, there is no objective ground truth for "good music." Professional audio engineers disagree on mix quality. Genres have contradictory quality norms.

2. **The "sounds professional" signal is multidimensional and context-dependent**: It involves timbre, arrangement, mix quality, performance quality, emotional resonance, genre conventions, and cultural context — no single reward model captures all dimensions simultaneously.

3. **Heavy-tailed reward misspecification**: The Catastrophic Goodhart paper (NeurIPS 2024) proves that if reward model error has heavy tails, **KL regularization fails** and policies can achieve arbitrarily high proxy reward with zero utility improvement. Music quality errors are almost certainly heavy-tailed (some quality dimensions are much harder to model than others).

4. **Evaluation bootstrapping problem**: We need human evaluation to validate reward models, but human evaluation is what we're trying to replace. The recursive nature means errors compound — a poorly calibrated reward model produces training data that trains worse reward models.

5. **Cultural and genre bias**: 94.3% of training data is Western music. Reward models encode culturally specific production norms as "universal quality," penalizing non-Western music traditions, experimental genres, and lo-fi aesthetics.

**Arguments against total pessimism**:

1. **We don't need perfection**: Even weak reward signals, properly regularized, can improve over baseline. MusicRL improved human preference from 50% to 65% with imperfect rewards.

2. **Ensemble approaches reduce single-metric risk**: Combining MAA, CLAP, discriminator, and rule-based rewards creates redundancy that's harder to exploit than any single metric.

3. **Best-of-N reranking works**: CMI-RewardBench shows monotonic improvement from N=1 to N=10, suggesting reward models capture enough signal for selection even if not for fine-grained optimization.

4. **The discriminator approach is fundamentally different**: GAPT shows that distributional constraints (matching real data distribution) can complement point-estimate rewards, providing qualitatively different regularization than KL alone.

### 7.4 Practical Failure Modes for MIDIForge

| Failure Mode | Mechanism | Mitigation |
|-------------|-----------|------------|
| Diversity collapse | Reward model favors "safe" outputs | Entropy regularization + diversity penalty |
| Genre homogenization | Western music bias in training data | Genre-conditional rewards + diverse references |
| Artifact amplification | Model learns artifacts that fool reward model | Artifact detector as hard constraint |
| Quality plateau | Discriminator saturates | Adversarial ratchet with refreshed references |
| Reward hacking at scale | Policy finds systematic exploits | Reward clipping + ensemble disagreement detection |
| Cultural bias | Non-Western traditions penalized | Culturally diverse evaluation panels |
| Short-form optimization | 10s window metrics miss long-form structure | Hierarchical evaluation at multiple timescales |

---

## 8. RECOMMENDED REWARD ARCHITECTURE FOR MIDIFORGE

### Multi-Scale, Multi-Signal Reward with Adversarial Regularization

```
R_total = Sum_i w_i * clip(R_i, tau_low, tau_high) - beta*KL(pi||pi_ref) - gamma*H(pi)

Where:
  R_1 = MAA_PQ(audio)             # Production quality (10s windows)
  R_2 = MAA_CE(audio)             # Content enjoyment (10s windows)
  R_3 = CLAP_score(text, audio)   # Text-audio alignment
  R_4 = -artifact_score(audio)    # Artifact detection penalty
  R_5 = D_realism(audio)          # GAPT-style discriminator
  R_6 = temporal_coherence(audio) # Long-form structure score
  R_rules = format/silence/duration penalties

  w_i learned via Pareto multi-objective optimization
  tau_low, tau_high = per-metric clip bounds (95th percentile)
  beta = 0.01-0.05 KL penalty
  gamma = 0.01 entropy bonus
```

### Training Pipeline

1. **Phase 1 — Pretrain reward components**: Train MAA, CLAP, discriminator, artifact detector independently
2. **Phase 2 — Calibrate against human preferences**: Collect 5k expert pairwise comparisons, verify reward model rankings match human rankings
3. **Phase 3 — RL fine-tuning with GAPT**: PPO with discriminator warmup (200 steps), adaptive gating, reward clipping
4. **Phase 4 — Continuous monitoring**: Track proxy reward vs. held-out human evaluation. If divergence exceeds threshold, pause training and recalibrate

### Key Principles

1. **No single metric is trustworthy alone** — use ensemble disagreement as a meta-signal
2. **Clip rewards aggressively** — prevent catastrophic Goodhart
3. **Maintain a human-in-the-loop** — periodic calibration checks with expert evaluation
4. **Genre-condition everything** — what's "good" depends on context
5. **Evaluate at multiple timescales** — 10s quality + full-track structure
6. **Best-of-N as a safety net** — even imperfect rewards enable effective reranking

---

## References (Consolidated)

### Papers
- [MusicRL: Aligning Music Generation to Human Preferences (Google, 2024)](https://arxiv.org/abs/2402.04229)
- [Meta Audiobox Aesthetics (Meta, 2025)](https://arxiv.org/abs/2502.05139)
- [CMI-RewardBench (2026)](https://arxiv.org/abs/2603.00610)
- [SMART: Symbolic Music Audio Reward Tuning (2025)](https://arxiv.org/html/2504.16839v1)
- [GAPT: Generative Adversarial Post-Training (2025)](https://arxiv.org/html/2511.17879v1)
- [KAD: No More FAD (ICML 2025)](https://arxiv.org/abs/2502.15602)
- [Aligning TTM Evaluation with Human Preferences / MusicPrefs (2025)](https://arxiv.org/abs/2503.16669)
- [MusicEval Dataset (2025)](https://arxiv.org/abs/2501.10811)
- [SongEval Benchmark (2025)](https://arxiv.org/abs/2505.10793)
- [A Survey on Evaluation Metrics for Music Generation (2025)](https://arxiv.org/abs/2509.00051)
- [Survey on Evaluation of Generative Models in Music (2025)](https://arxiv.org/html/2506.05104)
- [Rethinking MUSHRA (2024)](https://arxiv.org/abs/2411.12719)
- [Catastrophic Goodhart (NeurIPS 2024)](https://arxiv.org/abs/2407.14503)
- [Provably Mitigating Overoptimization (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/file/fa69e968b7319fd42524febd41475fb3-Paper-Conference.pdf)
- [Rethinking KL Regularization in RLHF (2025)](https://www.arxiv.org/pdf/2510.01555)
- [Reward Shaping to Mitigate Reward Hacking (2025)](https://arxiv.org/html/2502.18770v1)
- [Fourier Explanation of AI-Music Artifacts (2025)](https://arxiv.org/html/2506.19108v1)
- [Benchmarking Music Generation Models (ICASSP 2025)](https://arxiv.org/abs/2506.19085)
- [Original FAD Paper (2019)](https://arxiv.org/abs/1812.08466)
- [NISQA (2021)](https://arxiv.org/abs/2104.09494)
- [From Aesthetics to Human Preferences (2025)](https://arxiv.org/abs/2504.21815)
- [Towards Hallucination-Free Music (2025)](https://arxiv.org/html/2508.05011v1)
- [Cyborg Synchrony (2025)](https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2025.1593905/full)
- [AHELM: Holistic Evaluation of Audio-Language Models (2025)](https://arxiv.org/pdf/2508.21376)
- [Evaluating MLLMs on Music Perception (2025)](https://arxiv.org/abs/2510.22455)
- [Reward Hacking in RL — Lil'Log (2024)](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/)

### Tools & Datasets
- [KADTK — Kernel Audio Distance Toolkit](https://github.com/YoonjinXD/kadtk)
- [Meta Audiobox Aesthetics GitHub](https://github.com/facebookresearch/audiobox-aesthetics)
- [CMI-RewardBench GitHub](https://github.com/Haiwen-Xia/CMI-RewardBench)
- [Stability AI stable-audio-metrics](https://github.com/Stability-AI/stable-audio-metrics)
- [auraloss — PyTorch Audio Losses](https://github.com/csteinmetz1/auraloss)
- [Google ViSQOL](https://github.com/google/visqol)
- [NISQA GitHub](https://github.com/gabrielmittag/NISQA)
- [Sony FxNorm-Automix](https://github.com/sony/FxNorm-automix)
- [MusicEval Dataset — HuggingFace](https://huggingface.co/datasets/BAAI/MusicEval)
- [SongEval Dataset — HuggingFace](https://huggingface.co/datasets/ASLP-lab/SongEval)
- [MusicRL Demo Page](https://google-research.github.io/seanet/musiclm/rlhf/)
