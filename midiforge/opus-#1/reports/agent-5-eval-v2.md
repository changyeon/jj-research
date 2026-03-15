# Agent 5: Eval Architect Report v2 — Reward Signal Design for MIDIForge

## RESPONSE TO DEVIL'S ADVOCATE

The DA's core attack is correct: **v1 proposed a reward architecture that inherits every problem it identifies, without solving them.** The R_total formula created false confidence. This revision concedes the fundamental limitation and restructures around what actually works.

### Specific Critiques Addressed

**"Pareto optimization over 6+ components with different scales is intractable"** — Accepted. The 6-component weighted sum was overengineered. Revised architecture uses a 2-stage approach: hard constraints (artifact detection, format rules) as gates, then a single learned reward model for scoring survivors. No Pareto optimization needed.

**"KL regularization + reward clipping is proposed despite citing Catastrophic Goodhart proving KL fails"** — Fair. The v1 recommendation was incoherent. New position: KL is necessary but insufficient. The actual mitigation is **Best-of-N reranking instead of direct RL optimization** for early stages, which CMI-RewardBench shows works monotonically (N=1→10) without reward hacking risk. [EVIDENCED]

**"Bootstrapping circularity: need human eval to validate reward models, but reward models replace human eval"** — This circularity is real and **cannot be fully resolved**. The honest answer: reward models don't replace human eval. They reduce its frequency. We evaluate with humans periodically (every training checkpoint), use reward models for per-sample selection between checkpoints. This is how MusicRL worked — 300k human preferences, not continuous human scoring. [PROVEN]

**"Inter-annotator agreement alpha=0.38-0.45 is unreliable"** — Partially accepted. Alpha <0.667 is indeed problematic for absolute scoring. But for **pairwise preference** (which is better, A or B?), moderate agreement is sufficient because we only need the majority direction, not precise scores. CMI-RewardBench trained successfully on data with this agreement level and achieved 78.2% accuracy. The reward model can exceed individual annotator reliability by aggregating. [EVIDENCED]

**"5K expert comparisons at $25-50K is expensive"** — Accepted. MVE (Section 8) uses 50 clips to validate feasibility before committing to scale. If 50-clip validation fails, we don't spend $50K.

---

## 1. THE EVALUATION PROBLEM — RESOLVED (AS FAR AS POSSIBLE)

### 1.1 Why No Single Metric Works

Every objective metric has weak-to-moderate correlation with human quality judgment. The survey data: [PROVEN]

| Metric | Correlation with Human Pref | Fatal Flaw |
|--------|---------------------------|------------|
| FAD (VGGish) | r~0.52 | Population-only, Gaussian assumption |
| FAD-CLAP-MA | Best among FAD variants | Still population-only |
| CLAP Score | Moderate (alignment only) | Measures prompt adherence, not quality |
| MAA Production Quality | r=0.887 (natural music) | 10s window, weaker on synthetic |
| MAA Content Enjoyment | r=0.750 (natural music) | Gameable (SMART exceeded pro scores) |
| KAD/MAD | Better than FAD | New, limited validation |
| PESQ/POLQA/DNSMOS/NISQA | N/A for music | Speech-only. Do not use. |

**Bottom line**: MAA PQ at r=0.887 is the strongest per-sample music quality signal available. But r=0.887 on natural music drops on synthetic/AI-generated content (MAA lacks synthetic training data). Real-world correlation for MIDIForge outputs is likely r~0.6-0.7. [SPECULATIVE]

### 1.2 The Actual Solution: Tiered Evaluation Architecture

Instead of a single reward formula, use three tiers with different cost/reliability tradeoffs:

**Tier 1 — Hard Gates (automated, per-sample, instant)**
- Artifact detector: reject samples with clicks, pops, spectral spikes [PROVEN — >99% detection accuracy on AI music, Fourier analysis 2025]
- Format rules: correct duration, no silence > 2s, valid frequency range
- Cost: ~0. Run on every sample.

**Tier 2 — Learned Scorer (automated, per-sample, fast)**
- MAA Production Quality as primary signal (best available correlation) [EVIDENCED]
- Use for Best-of-N reranking: generate N rendering variants, pick highest MAA PQ
- Do NOT use for gradient-based RL optimization (reward hacking risk)
- Cost: ~0.01s per sample on GPU.

**Tier 3 — Human Calibration (expensive, periodic)**
- 50-100 pairwise comparisons per checkpoint
- Bradley-Terry aggregation into Elo scores
- Compare Elo ranking against Tier 2 ranking; if Spearman rho > 0.7, Tier 2 is still calibrated
- If rho drops below 0.7, retrain/recalibrate Tier 2
- Cost: ~$500 per checkpoint, run every 1-2 weeks

**Why this resolves the evaluation problem**: It doesn't claim to solve it perfectly. It acknowledges the circularity and manages it through periodic human recalibration. The key insight is that **Best-of-N reranking is much safer than RL optimization** — it selects from a bounded set rather than optimizing unboundedly against a proxy. CMI-RewardBench demonstrates monotonic gains with N. [EVIDENCED]

### 1.3 Concession: RL Needs Rethinking

The DA and Agent 2's own 35% success probability are honest signals. **Direct RL optimization of audio quality using current reward models is premature for MIDIForge.** The specific failure mode:

1. SMART optimized MAA CE -> scores exceeded professional recordings -> clearly gamed [PROVEN]
2. Catastrophic Goodhart proves KL alone doesn't prevent this with heavy-tailed errors [PROVEN]
3. Music quality errors ARE heavy-tailed (timbre is harder to model than loudness) [SPECULATIVE but well-motivated]

**Revised recommendation**: Use RL only for **well-defined sub-objectives** where reward is reliable:
- Note accuracy vs. ground truth MIDI (measurable, not subjective) [PROVEN]
- Temporal alignment / quantization error (measurable) [PROVEN]
- Text-prompt adherence via CLAP (moderate correlation but bounded) [EVIDENCED]

For the subjective "sounds professional" dimension: **Best-of-N reranking with MAA PQ, not RL.** [EVIDENCED]

For full RL on quality: wait until reward models improve. CMI-RewardBench (2026) is a step; the field needs r>0.85 per-sample correlation on synthetic music before RL is safe. [SPECULATIVE]

---

## 2. METRICS THAT MATTER FOR MIDIFORGE

### 2.1 Use These

| Metric | Role | Why | Evidence Level |
|--------|------|-----|---------------|
| MAA Production Quality | Primary quality scorer | r=0.887 on natural music, best available | [EVIDENCED] |
| Artifact detector (Fourier) | Hard gate | >99% on AI music artifacts | [PROVEN] |
| CLAP Score (LAION-MA) | Text adherence | Best correlation for prompt matching | [EVIDENCED] |
| KAD | Distributional eval | Better than FAD, no Gaussian assumption | [EVIDENCED] |
| BPM variance (librosa) | Temporal coherence | Direct, interpretable, no model needed | [PROVEN] |

### 2.2 Do Not Use These

| Metric | Why Not |
|--------|---------|
| PESQ/POLQA/ViSQOL | Speech-only, require reference, wrong domain |
| DNSMOS/NISQA | Speech-specific, no music understanding |
| FAD (VGGish) | Outdated embeddings, Gaussian assumption, use KAD instead |
| MAA Content Enjoyment | Gameable (SMART proved this), use PQ instead |
| Raw multi-signal R_total | Intractable weighting, false precision |

---

## 3. LEARNED QUALITY MODELS — WHAT ACTUALLY WORKS

### 3.1 Meta Audiobox Aesthetics (MAA)

**Use PQ, not CE.** SMART showed CE is gameable. PQ (Production Quality) measures technical attributes — clarity, fidelity, spectral balance — that are harder to exploit because they correlate with physical audio properties. [EVIDENCED]

**Architecture**: WavLM Transformer (12 layers, 768 dims), trained on 97k clips. Open-source. [PROVEN]

**Limitation**: 10-second receptive field. For full-track evaluation, aggregate windowed scores with variance penalty (high variance across windows = structural incoherence). [SPECULATIVE]

**Aggregation proposal**: Track_score = mean(window_PQ) - lambda * std(window_PQ), where lambda penalizes quality inconsistency across the track. [SPECULATIVE]

### 3.2 CMI-RewardBench / CMI-RM

**Most important recent development** (Feb 2026). Two-tower architecture, ~30M params, 78.2% accuracy on musicality preference — beats Gemini 3 Pro (65.8%) and Qwen3-Omni (60.4%). [PROVEN]

**Key for MIDIForge**: Best-of-N reranking with CMI-RM showed monotonic improvement N=1->10. This is the safest way to use reward models — selection, not optimization. [PROVEN]

**Limitation**: Moderate inter-annotator agreement (alpha=0.38-0.45) sets a ceiling. But the model exceeds individual annotators by aggregating signal. [EVIDENCED]

### 3.3 GAPT Discriminator (for RL if/when used)

The only demonstrated solution to reward hacking in music RL. Discriminator provides distributional constraint complementary to point-estimate rewards. [PROVEN for chord generation]

**Critical detail**: GAPT was validated on symbolic chord sequences, not audio. Transfer to audio-domain RL is unvalidated. [SPECULATIVE]

---

## 4. HUMAN EVALUATION — PRACTICAL PROTOCOL

### 4.1 Minimum Viable Protocol

For MIDIForge checkpoint validation:
- **50 pairwise comparisons** per evaluation round (A = MIDIForge output, B = Suno original)
- **5 raters** per pair (crowdsourced musicians from Prolific, screened with catch trials)
- **Question**: "Which sounds more like a professional studio recording?" [binary choice + confidence]
- **Aggregation**: Bradley-Terry model -> Elo scores
- **Cost**: ~$250-500 per round (50 pairs x 5 raters x $1-2/rating)
- **Frequency**: Every 1-2 weeks during active development

### 4.2 Active Learning Integration

After initial 50-pair validation:
1. Train CMI-RM or MAA on the labeled pairs
2. Use uncertainty sampling to select next 50 pairs where model is least confident
3. Label those -> retrain -> iterate
4. Expected: 3-4 rounds (150-200 pairs) to reach stable reward model calibration

**Cost for full calibration**: ~$1,000-2,000 over 6-8 weeks. [EVIDENCED — active learning typically reduces labeling by 3-5x vs. random sampling]

### 4.3 Datasets to Leverage

| Dataset | Size | What it provides | Status |
|---------|------|-----------------|--------|
| MusicPrefs | 183k clips | Pairwise quality/musicality preferences | [PROVEN] |
| MusicEval | 2,748 clips | Expert ratings on 31 models | [PROVEN] |
| CMI-Pref | 4,027 pairs | Expert-annotated multimodal preferences | [PROVEN] |
| SongEval | 2,399 songs | 5-dimension professional ratings | [PROVEN] |

These can be used to pre-train reward models before MIDIForge-specific fine-tuning.

---

## 5. REWARD DESIGN — REVISED

### 5.1 Architecture (Simplified)

```
GATE:  artifact_detector(audio) == PASS  AND  format_rules(audio) == PASS
       | (reject failures)
SCORE: MAA_PQ(audio, 10s windows) -> aggregate with variance penalty
       |
USE:   Best-of-N selection (N=4-8 rendering variants)
```

That's it. No 6-component weighted sum. No Pareto optimization. No direct RL on quality.

### 5.2 When (If Ever) to Add RL

**Prerequisites before RL on quality** (all must be met):
1. Per-sample reward correlation r>0.80 on MIDIForge-specific outputs (validated against human eval)
2. Reward model demonstrates robustness: scores don't increase when injecting known-bad artifacts
3. GAPT-style discriminator trained on professional music references achieves >70% realism classification
4. Best-of-N reranking plateau demonstrated (diminishing returns beyond N=16)

**If prerequisites met**, use GAPT framework:
- PPO with discriminator warmup (200 steps), adaptive gating
- KL penalty beta=0.01 + reward clipping at 95th percentile
- Monitor human eval Elo vs. reward model ranking: halt if Spearman rho < 0.6

**If prerequisites NOT met within 3 months**: Accept that RL on quality is infeasible for this project. Focus on Best-of-N + pipeline engineering. [This is the honest answer.]

### 5.3 Sub-Objectives Where RL IS Safe

| Objective | Reward Signal | Reliability | RL-Safe? |
|-----------|--------------|-------------|----------|
| Note accuracy | F1 vs. MIDI ground truth | r~1.0 (exact) | Yes [PROVEN] |
| Quantization | Timing deviation in ms | r~1.0 (exact) | Yes [PROVEN] |
| Prompt adherence | CLAP cosine similarity | r~0.6-0.7 | Maybe, with caution [EVIDENCED] |
| Production quality | MAA PQ | r~0.6-0.7 on synthetic | No — use Best-of-N [EVIDENCED] |
| Musical enjoyment | MAA CE / CMI-RM | r~0.5-0.6, gameable | No [PROVEN — SMART failure] |

---

## 6. RADICAL IDEAS — POST-KILL-LIST

### Accepted Kills
- **Physiological signals (EEG/GSR)**: Killed. Too expensive, too noisy, wrong timescale for this project. No rehabilitation possible.

### Surviving Ideas

#### 6.1 Genre-Conditional Rewards [REAL — not radical]

The DA correctly notes this shouldn't be "radical." It's obviously necessary. Implementation:

**2-week plan**:
- Week 1: Compute MAA PQ scores on 1,000 professional tracks across 10 genres. Verify score distributions differ by genre. Build genre-conditional z-score normalization.
- Week 2: Integrate genre classifier (CLAP-based, off-the-shelf) into evaluation pipeline. Validate that genre-normalized scores reduce bias on non-Western music.

**Success criterion**: Genre-normalized MAA PQ has higher Spearman correlation with human preference than raw MAA PQ on a 50-clip test set spanning 5+ genres. [SPECULATIVE that correlation improves, but implementation is low-risk]

#### 6.2 Quality Diff Model [MAYBE — viable with available data]

**2-week plan**:
- Week 1: Collect 500 draft-mix/master pairs from open datasets (MUSDB18 multitracks, MedleyDB). Compute mel spectrogram differences. Train lightweight U-Net to predict spectral delta.
- Week 2: Evaluate: does predicted delta magnitude correlate with MAA PQ? (High delta = low quality = low PQ). Cross-validate on held-out pairs.

**Success criterion**: Spearman rho > 0.5 between predicted delta magnitude and MAA PQ score on held-out set. [SPECULATIVE — data exists but domain shift from mixing to AI artifacts is unknown]

#### 6.3 Multimodal LLM as Coarse Filter [MAYBE — limited but useful]

NOT as a fine-grained scorer. Use Gemini 2.5 Pro (MWR=0.803 on audio tasks) or Qwen3-Omni to:
- Reject obviously bad outputs ("does this audio contain clicks, distortion, or silence?")
- Provide textual rationale for why a sample is bad (useful for debugging)
- Cost: ~$0.01/sample at API prices

**Evidence**: LLM judges achieve 83.8% +/-1 agreement with human ratings for coarse quality. [EVIDENCED] But only 65.8% on fine-grained musicality (CMI-RewardBench). [PROVEN]

**Not worth a 2-week plan** — it's an API call. Integrate as a Tier 1.5 gate between artifact detection and MAA scoring.

#### 6.4 Self-Supervised on Production Stages [MAYBE — promising but data-scarce]

**Concept**: Learn quality representation from rough->mixed->mastered ordering without explicit labels.

**Honest assessment**: Multi-stage production data is scarce. MUSDB18 has 150 tracks with stems but not full production stages. Would need to partner with mastering studios or use AI mastering services (LANDR, CloudBounce) to synthetically create stages.

**Not ready for 2-week plan** — data collection alone takes longer. Park for Phase 2.

#### 6.5 Adversarial Quality Ratchet [SPECULATIVE — extension of GAPT]

**Only relevant if/when RL prerequisites (Section 5.2) are met.** Park for Phase 2.

---

## 7. RISK REGISTER

### Risk 1: Reward Model Scores Don't Correlate with "Sounds Professional" on MIDIForge Outputs

**Probability**: HIGH (MAA trained on natural music, not AI-enhanced re-renders)
**Impact**: CRITICAL (entire quality optimization becomes meaningless)
**Detection**: MVE experiment (Section 8) — measure correlation on 50 clips in week 1
**Mitigation**: If correlation < 0.5, abandon automated quality scoring. Fall back to pure human evaluation with Best-of-N selection (human picks best of 4 variants). This is slower but guaranteed to work.
**Fallback cost**: ~$5/song for human selection (5 raters x $1/comparison x 1 comparison). Acceptable for MVP.

### Risk 2: Best-of-N Reranking Plateaus at Low Quality

**Probability**: MEDIUM (depends on whether the rendering pipeline CAN produce studio-quality output at all)
**Impact**: HIGH (even the best of N bad options is still bad)
**Detection**: Run N=16 variants through human eval. If best-of-16 still loses to Suno original >60% of the time, the rendering pipeline is the bottleneck, not the selection.
**Mitigation**: This is actually the DA's "first experiment" — if VSTi re-rendering is inherently worse than Suno, the problem isn't evaluation, it's the pipeline. Eval can't fix a bad pipeline.

### Risk 3: Goodhart Collapse if RL is Attempted

**Probability**: HIGH (demonstrated by SMART, predicted by theory)
**Impact**: HIGH (model produces "high-scoring" audio that sounds worse)
**Detection**: Monitor divergence between reward model score and periodic human eval Elo. Alert if scores increase but Elo doesn't.
**Mitigation**: Don't do RL on quality until prerequisites in Section 5.2 are met. Use Best-of-N only. If RL is attempted and Goodhart collapse detected, immediately rollback to last human-validated checkpoint and disable RL quality reward.

---

## 8. MINIMUM VIABLE EXPERIMENT (MVE)

### Goal
Determine whether MAA Production Quality can serve as a useful ranking signal for MIDIForge outputs.

### Setup (1 week, 1 person, ~$300)

**Step 1 — Generate test clips (Day 1)**
- Select 10 Suno-generated songs (diverse: pop, rock, electronic, jazz, classical-inspired)
- For each song, create 5 rendering variants:
  - Variant A: Suno original
  - Variant B: Re-rendered through Surge XT (default presets)
  - Variant C: Re-rendered through VSCO2 CE (orchestral presets)
  - Variant D: Variant B with Pedalboard mixing (EQ + reverb + compression)
  - Variant E: Degraded version (added noise, clipping) as sanity check
- Total: 50 audio clips

**Step 2 — Compute automated scores (Day 2)**
- Run MAA (all 4 dimensions) on all 50 clips
- Run artifact detector on all 50 clips
- Run CLAP score (original prompt -> audio) on all 50 clips
- Tools: `pip install audiobox-aesthetics`, `kadtk`, Stability AI `stable-audio-metrics`

**Step 3 — Collect human judgments (Days 3-5)**
- Platform: Prolific (pre-screened for "plays a musical instrument" or "works in audio")
- Task: 50 pairwise comparisons (each clip vs. Suno original)
- 5 raters per pair = 250 individual ratings
- Question: "Which sounds more like a professional studio recording?"
- Cost: 250 ratings x $1.20/rating = $300
- Include 5 catch trials (obvious quality difference) to filter inattentive raters

**Step 4 — Analyze correlation (Day 6)**
- Compute Bradley-Terry scores from pairwise preferences -> human quality ranking of all 50 clips
- Compute Spearman rank correlation between:
  - MAA PQ ranking vs. human ranking
  - MAA CE ranking vs. human ranking
  - CLAP score ranking vs. human ranking
  - Artifact count vs. human ranking
- Compute: does Best-of-5 selection using MAA PQ match human's Best-of-5?

### Success Thresholds

| Metric | Threshold | Interpretation |
|--------|-----------|----------------|
| MAA PQ vs. human Spearman rho | > 0.7 | MAA PQ is useful for reranking |
| MAA PQ vs. human Spearman rho | 0.5 - 0.7 | MAA PQ provides weak signal; combine with other metrics |
| MAA PQ vs. human Spearman rho | < 0.5 | MAA PQ is unreliable for MIDIForge; need custom reward model |
| Best-of-5 match rate | > 60% | Automated selection is viable |
| Degraded clip (E) always ranked last | 100% | Sanity check passed |
| Catch trial filter rate | < 20% | Rater pool is reliable |

### Decision Tree After MVE

```
rho > 0.7  -> Use MAA PQ for Best-of-N. Proceed to human calibration (Section 4).
0.5 < rho < 0.7 -> Fine-tune MAA on MIDIForge-specific pairs (50 additional labeled pairs). Re-test.
rho < 0.5  -> MAA is not useful. Options:
              a) Train custom reward model on MusicPrefs + MIDIForge pairs
              b) Fall back to pure human selection (~$5/song)
              c) Re-evaluate whether the rendering pipeline itself is the problem
```

### Tools Required
- Python 3.10+, PyTorch 2.0+
- `audiobox-aesthetics` (Meta, open-source, pip install)
- `stable-audio-metrics` (Stability AI, GitHub)
- `kadtk` (KAD toolkit, GitHub)
- `librosa` (BPM/rhythm analysis)
- DawDreamer + Surge XT + VSCO2 CE (rendering)
- Prolific account ($300 budget)

---

## 9. ANSWERING THE HARD QUESTIONS

**Q8 from DA: "Is the reward signal problem solvable within your timeline?"**

Partially. Per-sample quality scoring at r>0.85 is NOT achievable with current models on AI-enhanced music. But **pairwise ranking** (is A better than B?) at 78% accuracy IS achievable (CMI-RM) and sufficient for Best-of-N selection. The reward signal is good enough for selection, not for optimization. [EVIDENCED]

**Q: "If humans can't agree (alpha=0.38-0.45), no reward model will learn it"**

Partially wrong. Individual annotators disagree, but the **majority vote is stable**. CMI-RM trained on this noisy data still achieves 78.2% preference prediction — because it learns the aggregate signal, not individual opinions. The ceiling isn't individual agreement; it's whether the aggregate preference direction is consistent. With 5 raters per pair, majority vote reliability exceeds individual annotator reliability. [EVIDENCED]

**Q: "What counts as 'professional reference' for the discriminator?"**

For MIDIForge specifically: **commercially released tracks in the same genre as the target.** Not "all professional music" — genre-conditioned references. Use MusicCaps (5.5k clips with genre labels) or FMA (106k tracks with genre tags) as reference pools, filtered by genre match to the input prompt. [PROVEN — datasets exist and are labeled]

**Q: "How do you aggregate 10s MAA windows to full-track scores?"**

mean(PQ) - lambda * std(PQ), where lambda=0.5 (tunable). High mean = good average quality. Low std = consistent quality across the track. This is [SPECULATIVE] but testable in the MVE by comparing windowed-aggregate scores against human full-track ratings.

---

## REFERENCES

### Critical Papers
- [MusicRL (Google, 2024)](https://arxiv.org/abs/2402.04229) — RLHF for music, 300k preferences
- [Meta Audiobox Aesthetics (2025)](https://arxiv.org/abs/2502.05139) — 4-axis quality model, open-source
- [CMI-RewardBench (2026)](https://arxiv.org/abs/2603.00610) — Music reward model benchmark, 78.2% accuracy
- [SMART (2025)](https://arxiv.org/html/2504.16839v1) — MAA as RL reward, demonstrated Goodhart failure
- [GAPT (2025)](https://arxiv.org/html/2511.17879v1) — Discriminator prevents reward hacking
- [Catastrophic Goodhart (NeurIPS 2024)](https://arxiv.org/abs/2407.14503) — KL regularization fails with heavy-tailed errors
- [KAD (ICML 2025)](https://arxiv.org/abs/2502.15602) — Better than FAD
- [MusicPrefs (2025)](https://arxiv.org/abs/2503.16669) — 183k pairwise preferences
- [MusicEval (2025)](https://arxiv.org/abs/2501.10811) — 2,748 expert-rated clips
- [Fourier AI-Music Artifacts (2025)](https://arxiv.org/html/2506.19108v1) — >99% artifact detection
- [Survey on Music Gen Eval Metrics (2025)](https://arxiv.org/abs/2509.00051) — Metrics poorly correlate with human judgment

### Tools
- [audiobox-aesthetics](https://github.com/facebookresearch/audiobox-aesthetics)
- [CMI-RewardBench](https://github.com/Haiwen-Xia/CMI-RewardBench)
- [KADTK](https://github.com/YoonjinXD/kadtk)
- [stable-audio-metrics](https://github.com/Stability-AI/stable-audio-metrics)
- [MusicEval on HuggingFace](https://huggingface.co/datasets/BAAI/MusicEval)
