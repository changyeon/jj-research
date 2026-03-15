# MIDIForge Eval Architecture v2: Reward Signal for Studio-Quality Music RL

**Agent 5 — Eval Architect, Revised Report**
**Date: 2026-03-16**

---

## 0. Response to Devil's Advocate

### DA's core attack: "You document why metrics are unreliable, then recommend using them anyway."

**This is correct.** v1 was intellectually honest about weaknesses but then proposed the same weak metrics in the reward stack. v2 resolves this contradiction.

### DA's specific critiques, addressed:

| Critique | Response |
|----------|----------|
| MAA-PQ at weight 0.25 despite 10s window and poor domain fit | **Accepted.** Demoted to Tier 2. Replaced by MAD + SongEval-trained model in Tier 1. |
| "Combining weak signals doesn't fix weakness" | **Partially accepted.** Multi-signal doesn't eliminate gaming, but it raises the bar — gaming 5 signals simultaneously is harder than gaming 1. The real fix is circuit breakers + periodic human recalibration. v2 makes this explicit. |
| SongEval > MAA claim lacks specific numbers | **Accepted.** I had no SRCC comparison. Marked [EVIDENCED] not [PROVEN]. The ICASSP 2026 challenge will produce these numbers. |
| Quality Diff Model lacks cited paired dataset | **Accepted.** Now cites Cambridge Multitracks, MedleyDB, ENST-Drums. |
| 7-component reward instability | **Accepted.** v2 reduces to 4 core signals + 2 gates. Simpler. |
| 8 models to build/calibrate is a full project | **Accepted.** v2 MVE uses only off-the-shelf models. Zero custom training. |
| 5k expert pairs at $50-100/hr is expensive | Addressed: MVE requires 0 expert annotation. Full system budgets 2k pairs (~$15k at $7.50/pair via Prolific with screened musicians). |

### DA's cross-cutting evaluation attack:

> "If you train RL on a near-random reward signal, you get random policy updates."

**This is the central problem. Here is my concrete resolution:**

1. **FAD (tau=0.14) should NEVER be used as an RL reward.** [PROVEN] — the data is unambiguous.
2. **MAD (tau=0.62) is the best distributional metric** but is reference-based, not per-sample — unsuitable as a per-step RL reward. [PROVEN]
3. **The viable per-sample reward path is: SongEval-trained models + Human-CLAP + artifact gating.** SongEval models outperform MAA on human-perceived quality [EVIDENCED]. Human-CLAP adds +0.25 SRCC over vanilla CLAP [PROVEN]. Artifact gating is a hard constraint, not a soft reward.
4. **If even this combined signal doesn't correlate above tau=0.4 with human judgments on our domain (AI-generated music), RL is not viable and we should switch to DPO with human preference data only.** This is the kill criterion.

---

## 1. Objective Metrics: What Actually Works

### The Brutal Truth

| Metric | Tau with Human Prefs | Verdict |
|--------|---------------------|---------|
| FAD (VGGish) | 0.14 | **Useless.** Near-random. [PROVEN] |
| FAD (CLAP-LAION) | ~0.3 (estimated) | **Marginal.** Embedding choice helps but not enough. [EVIDENCED] |
| MAD | **0.62** | **Best distributional metric.** Use for checkpoint selection. [PROVEN] |
| CLAPScore | Low (quality), moderate (alignment) | **Text-adherence only.** [PROVEN] |
| Human-CLAP | +0.25 SRCC over CLAP | **Best per-sample alignment signal.** [PROVEN] |
| MAA-PQ | Unknown tau; 10s window | **Useful but limited.** Not validated on AI-generated music. [EVIDENCED] |
| MR-STFT | N/A (fidelity metric) | **Artifact detection only.** Not a quality metric. [PROVEN] |

**Key references:**
- FAD tau=0.14: [Huang et al., 2025 — MAD & MusicPrefs](https://arxiv.org/abs/2503.16669) [PROVEN]
- MAD tau=0.62: Same paper [PROVEN]
- Human-CLAP +0.25: [Human-CLAP, 2025](https://arxiv.org/abs/2506.23553) [PROVEN]
- "Widely used metrics align poorly with human preferences": [Survey on Eval Metrics, 2025](https://arxiv.org/abs/2509.00051) [PROVEN]
- 60% annotator agreement on music quality: [Preference-Based Learning in Audio, 2025](https://arxiv.org/abs/2511.13936) [PROVEN]

### What This Means for MIDIForge

**DO NOT use FAD as an RL reward.** Period. FAD is acceptable only as a coarse distribution-level sanity check during development.

**MAD is the gold standard for checkpoint selection** but requires a reference corpus and is not per-sample — cannot drive per-step RL updates.

**Per-sample rewards must come from learned models** (Section 2), not classical metrics.

---

## 2. Learned Quality Models: The Actual Reward Sources

### 2.1 SongEval-Trained Models [EVIDENCED]

**Paper:** [SongEval (May 2025)](https://arxiv.org/abs/2505.10793) | [Dataset](https://huggingface.co/datasets/ASLP-lab/SongEval) | [Code](https://github.com/ASLP-lab/SongEval)

**Why this is our primary reward source:**
- 5 dimensions: coherence, memorability, naturalness, structure clarity, musicality
- 2,399 songs, 140+ hours, 16 professional annotators
- Models trained on SongEval outperform Audiobox Aesthetics on human-perceived quality [EVIDENCED]
- [ICASSP 2026 Challenge](https://aslp-lab.github.io/Automatic-Song-Aesthetics-Evaluation-Challenge/) will produce competitive models we can directly use
- Coherence and structure clarity address the temporal gap that MAA misses

**Limitation:** Trained on full-length songs. Applicability to 10-30s RL rollouts needs validation. [SPECULATIVE]

---

### 2.2 Meta Audiobox Aesthetics (MAA) [PROVEN — exists; EVIDENCED — usefulness]

**Paper:** [Feb 2025](https://arxiv.org/abs/2502.05139) | [Code](https://github.com/facebookresearch/audiobox-aesthetics)

**v1 put this at Tier 1, weight 0.25. DA correctly attacked this. v2 demotion:**
- 10s receptive field cannot evaluate structure [PROVEN]
- Trained on diverse audio, not professional music production [PROVEN]
- [Cyanite.ai review](https://cyanite.ai/2026/02/12/meta-audiobox-aesthetics-review/) questions music-specific validity [EVIDENCED]

**Retained role:** Production Quality (PQ) axis only, as a secondary signal for low-level audio fidelity. Not a primary reward.

---

### 2.3 CMI-RewardBench & CMI-RMs [PROVEN — exists; EVIDENCED — quality]

**Paper:** [CMI-RewardBench (Mar 2026)](https://arxiv.org/abs/2603.00610) | [Code](https://github.com/Haiwen-Xia/CMI-RewardBench)

- 110k pseudo-labeled + 4,027 human-annotated preference pairs
- 31 expert annotators, diverse genres/instruments
- CMI-RMs: parameter-efficient reward model family
- **This is the benchmark we must evaluate against** [PROVEN]

**DA concern:** "Brand new, may have unresolved issues." **Response:** Fair, but it's the only standardized music reward benchmark. Use it with awareness of its recency.

---

### 2.4 MR-FlowDPO Framework [PROVEN — exists and works]

**Paper:** [MR-FlowDPO (Dec 2025)](https://arxiv.org/abs/2512.10264) | [Code](https://github.com/lonzi/mrflow_dpo)

Three-axis reward: text alignment + production quality + semantic consistency.
MR-FlowDPO-1B beats MelodyFlow-1B by +43.3% in quality (95% CI). [PROVEN]

**Key insight:** Multi-reward DPO is viable and produces measurable gains. This validates the multi-signal approach despite DA's concern about combining weak signals.

---

## 3. Human Evaluation: Datasets and Protocol

### Available Datasets

| Dataset | Scale | Annotators | Dimensions | Link |
|---------|-------|------------|------------|------|
| MusicPrefs | 183k clips | Crowdsourced | Fidelity, musicality | [arxiv](https://arxiv.org/abs/2503.16669) |
| MusicEval | 2,748 clips | 14 experts | Impression, alignment | [HuggingFace](https://huggingface.co/datasets/BAAI/MusicEval) |
| CMI-Pref | 4,027 pairs | 31 experts | Musicality, alignment, confidence | [GitHub](https://github.com/Haiwen-Xia/CMI-RewardBench) |
| SongEval | 2,399 songs | 16 professionals | 5 dimensions | [HuggingFace](https://huggingface.co/datasets/ASLP-lab/SongEval) |

All [PROVEN] to exist and be publicly available.

### Protocol for MIDIForge

**Use pairwise preference (Bradley-Terry), not MUSHRA.** [EVIDENCED — better for generative music evaluation per MusicRL and benchmarking studies]

Rationale: MUSHRA anchors to a reference, penalizing outputs that differ from the reference even if subjectively better. Pairwise preference has lower cognitive load and higher consistency for music. [EVIDENCED per [Benchmarking Music Generation, 2025](https://arxiv.org/abs/2506.19085)]

### Active Learning Budget

- Bootstrap: CMI-Pref-Pseudo (110k) — free [PROVEN]
- Validation floor: 2k expert-annotated pairs via Prolific (~$15k at $7.50/pair with screened musicians) [SPECULATIVE — cost estimate]
- Active selection: Uncertainty + diversity sampling reduces annotation by 30-70% [EVIDENCED per [Preference-Based Learning in Audio, 2025](https://arxiv.org/abs/2511.13936)]

---

## 4. Reward Design for RL: The Revised Stack

### DA's key challenge: "Combining multiple weak signals doesn't eliminate gaming."

**My response:** Correct for soft rewards. The fix is a **two-layer architecture:**
1. **Hard gates** (binary veto): If any gate fires, reward = minimum. Gates are NOT optimized against — they're constraint boundaries.
2. **Soft rewards** (scalar): Combined signal that RL optimizes. Multi-signal raises the gaming bar.

### Revised Reward Architecture

```
IF artifact_gate(audio) FAILS:  R = -1.0  (hard veto)
IF diversity_gate(batch) FAILS: R = -1.0  (hard veto — entropy below threshold)
ELSE:
  R = 0.35 * R_songeval_musicality  (SongEval-trained model)
    + 0.30 * R_text_alignment        (Human-CLAP)
    + 0.20 * R_production_quality    (MAA-PQ, windowed)
    + 0.15 * R_semantic_consistency  (self-supervised repr.)
    - beta * D_KL(pi || pi_ref)
```

**Changes from v1:**
- Reduced from 7 soft signals to 4 [EVIDENCED — fewer signals = more stable multi-objective RL]
- Promoted artifact detection and diversity from soft rewards to hard gates
- SongEval replaces MAA as primary quality signal [EVIDENCED]
- Human-CLAP replaces vanilla CLAP [PROVEN improvement]
- Removed instrument realism as a separate reward (folded into SongEval musicality)

### KL Regularization [PROVEN — necessary but insufficient]

beta = adaptive, increased when batch diversity drops below threshold.

**DA concern:** "Catastrophic Goodhart shows KL alone doesn't fix heavy-tailed misspecification."
**Response:** Agreed. That's why KL is combined with hard gates. KL prevents drift; gates prevent catastrophic failure modes. Neither alone is sufficient. [EVIDENCED per [Catastrophic Goodhart](https://openreview.net/forum?id=UXuBzWoZGK)]

### Discriminator-Based Rewards (GAPT) [EVIDENCED]

**Paper:** [GAPT (Nov 2025)](https://arxiv.org/html/2511.17879)

Retained from v1. A discriminator trained on professional music provides a "realism" signal that complements the learned reward and resists the specific failure modes of each:
- Repetitive outputs exploiting quality reward -> low realism [EVIDENCED]
- Outputs chasing realism but ignoring task -> poor quality reward [EVIDENCED]

**Phase:** Add GAPT in Phase 2, after basic reward stack is validated. Not in MVE.

### Algorithm: GRPO -> PPO+GAPT [EVIDENCED]

Start with GRPO (proven in SMART, no value function needed). Graduate to PPO+GAPT if diversity collapse occurs despite gates. [EVIDENCED per [SMART](https://arxiv.org/abs/2504.16839)]

**Kill criterion:** If reward-human correlation < tau=0.4 after MVE, abandon online RL. Fall back to offline DPO with human preference data. [SPECULATIVE — threshold is a judgment call]

---

## 5. Music-Specific Dimensions

### 5.1 Temporal Coherence — The Core Unsolved Problem [PROVEN — unsolved]

No current reward model evaluates structure beyond 10 seconds. This is the single biggest gap.

**Concrete approaches (ranked by feasibility):**
1. **SongEval coherence dimension** — purpose-built, professional annotations. Use SongEval-trained model directly. [EVIDENCED]
2. **Self-similarity matrix comparison** — compute SSM of generated piece, compare to genre-matched reference SSMs. No training needed. [EVIDENCED — SSMs are standard in MIR]
3. **Music language model perplexity** — lower perplexity = more coherent. Requires a pretrained music LM. [SPECULATIVE]

### 5.2 Artifact Detection [PROVEN — artifacts are well-characterized]

Six artifact types catalogued in v1 (aliasing, mirroring, tonal ringing, spectral holes, clicks/pops, metallic timbre). Detection via MR-STFT anomaly thresholding is straightforward. [PROVEN — [auraloss](https://github.com/csteinmetz1/auraloss)]

**Implementation:** Binary classifier on multi-resolution spectrograms. Train on synthetic artifacts + clean audio. This is the artifact gate in the reward stack.

### 5.3 Mix Quality [EVIDENCED]

Captured partially by MAA-PQ. Additionally measurable via:
- LUFS loudness compliance (objective, computable) [PROVEN]
- Spectral centroid distribution vs genre norms [PROVEN]
- Stereo correlation coefficient [PROVEN]

These are cheap, objective features that can augment learned rewards.

---

## 6. Radical Ideas — Revised

### Responding to DA Kill List

**6.4 Physiological Signals (EEG/GSR): KILLED.** DA is right. Equipment cost, individual variation, and emotion!=quality make this impractical. Removed entirely.

### Surviving Ideas with Implementation Status

#### 6.1 Quality Diff Model [SPECULATIVE — novel application]

**DA critique:** "No cited paired dataset."

**Response with concrete datasets:**
- [MedleyDB](https://medleydb.weebly.com/): 122 multitracks with stems and mixes
- [Cambridge Multitracks](https://www.cambridge-mt.com/ms/mtk/): 300+ multitrack sessions
- [ENST-Drums](https://perso.telecom-paristech.fr/griMDIFORGEon/ENST-drums/): Drum recordings with separated stems

**2-week plan (if selected for implementation):**
- Week 1: Collect 500 (rough mix, mastered) pairs from Cambridge Multitracks. Train U-Net to predict spectral difference. Evaluate L1 reconstruction quality.
- Week 2: Integrate as dense reward signal in toy RL setting (single instrument). Measure if training converges faster than scalar reward.

#### 6.2 Multimodal LLM as Judge [SPECULATIVE — promising but slow]

GPT-4o: 50.8% exact agreement, 83.8% +/-1 agreement with humans. [PROVEN per [AudioJudge, 2025](https://arxiv.org/pdf/2507.12705)]

**Use case:** Validation oracle for checkpoint selection, NOT per-step reward. Too slow ($0.01-0.05/sample) and non-differentiable.

#### 6.3 Self-Supervised Production Stage Training [SPECULATIVE]

**DA rated: MAYBE.** Retained. Paired data availability is the bottleneck — addressed by Cambridge Multitracks citation above.

#### 6.5 Genre-Conditional Rewards [EVIDENCED — architecturally straightforward]

**DA rated: REAL.** Retained. Genre embedding from CLAP as auxiliary input to reward model. CMI-Pref covers diverse genres for training.

#### 6.6 Ensemble of Micro-Judges [EVIDENCED — good engineering practice]

**DA rated: REAL.** Retained. Each micro-judge is cheap to train and replace. Ensemble disagreement = calibrated uncertainty.

---

## 7. Honest Weaknesses — Strengthened

### 7.1 Goodhart's Law: Concrete Failure Modes [PROVEN]

**SMART demonstrated this directly:** Over-optimization of MAA rewards "dramatically reduces diversity of model outputs." [PROVEN per [SMART](https://arxiv.org/abs/2504.16839)]

**MusicRL demonstrated partial failure:** "Text adherence and quality only account for a part of human preferences." Even 300k human labels capture only partial quality. [PROVEN per [MusicRL](https://arxiv.org/abs/2402.04229)]

**v2 mitigation (concrete, not handwaved):**
1. Hard gates on artifacts and diversity — not optimizable by RL [EVIDENCED]
2. Adaptive beta KL — increases when diversity drops [EVIDENCED per RLHF literature]
3. Monthly human recalibration — 200 pairwise comparisons to check reward-human correlation drift [SPECULATIVE — untested cadence]
4. Kill criterion: If tau drops below 0.3, retrain reward model or abandon RL for DPO [SPECULATIVE]

### 7.2 The 60% Agreement Problem [PROVEN]

Music quality annotation achieves only 60% inter-rater agreement. This means the ground truth ceiling for any reward model is ~60% — no model can exceed the reliability of its labels.

**Implication:** Don't chase tau > 0.6. Instead, decompose quality into dimensions where agreement is higher:
- "Are there audible artifacts?" (expected agreement: >90%) [SPECULATIVE]
- "Does this match the text description?" (expected agreement: ~75%) [EVIDENCED per text summarization analogy]
- "Is this well-produced?" (expected agreement: ~65%) [SPECULATIVE]
- "Is this enjoyable?" (expected agreement: ~50%) [EVIDENCED per MusicRL]

Focus RL rewards on high-agreement dimensions. Leave low-agreement dimensions to the base model.

### 7.3 Is RL Fundamentally Viable for Music Quality? [SPECULATIVE]

**Arguments for giving up on RL:**
- Best per-sample reward (SongEval-trained) has unknown tau on AI-generated music
- 10s reward windows miss song-level structure
- SMART's only success was piano with a soundfont — massive gap to multi-instrument professional production

**Arguments for proceeding (cautiously):**
- MR-FlowDPO proved multi-reward optimization produces measurable quality gains [PROVEN]
- DPO is a viable fallback that avoids the reward model problem entirely [PROVEN]
- Production quality (distinct from artistic quality) IS measurable and trainable [EVIDENCED]

**My honest assessment:** RL for "studio quality" production is viable. RL for "good music" is not. MIDIForge should scope the reward to production quality only and accept that compositional quality comes from the base model. [SPECULATIVE — informed judgment]

---

## 8. RISK REGISTER

### Risk 1: Reward signal is near-random on AI-generated music

**Probability:** MEDIUM (40%). All existing reward models were trained/validated on human-created or cleanly-generated music, not on Suno/Udio output specifically.

**Impact:** CRITICAL. RL produces garbage or actively degrades quality.

**Mitigation:**
1. MVE (Section 9) validates reward-human correlation before any RL training
2. Kill criterion: tau < 0.3 on 50 AI-generated clips -> abandon online RL, switch to DPO with human labels
3. Fallback: Use MAD for offline checkpoint selection instead of per-step reward

**Detection:** MVE results in Week 2.

---

### Risk 2: Multi-signal reward causes unstable RL training

**Probability:** MEDIUM (35%). Multi-objective RL with 4+ signals is known to be finicky. Weight sensitivity, reward scale mismatches, and conflicting gradients are common.

**Impact:** HIGH. Training doesn't converge, wasting compute.

**Mitigation:**
1. Start with SINGLE reward (SongEval musicality only) to establish baseline
2. Add signals incrementally, validating stability after each addition
3. Normalize all rewards to zero-mean unit-variance per batch
4. Use hard gates (not soft penalties) for constraints — removes 2 signals from optimization

**Detection:** Monitor reward variance and policy entropy during training. Divergence = instability.

---

### Risk 3: Temporal coherence remains unaddressable at reward scale

**Probability:** HIGH (60%). No current reward model operates beyond 10 seconds. Song-level coherence is fundamentally hard to score automatically.

**Impact:** MEDIUM. RL produces locally good but globally incoherent music.

**Mitigation:**
1. SongEval coherence model is the best available signal — use it even if imperfect
2. Self-similarity matrix comparison as a structural proxy (no training needed)
3. Accept that coherence may need to come from the base model, not from RL fine-tuning
4. Long-term: Train a music LM and use perplexity as coherence proxy

**Detection:** Human evaluation of 10 full-length outputs at each checkpoint.

---

## 9. MINIMUM VIABLE EXPERIMENT (MVE)

**Goal:** Measure whether off-the-shelf reward models correlate with human quality judgments on AI-generated music. If not, RL is dead before it starts.

### Setup (2 weeks, ~$500)

**Week 1: Data collection and scoring**

1. **Collect 50 clips:** 25 from Suno, 25 from Udio. 10 genres x 5 clips. Each clip 15-30 seconds. [PROVEN — these platforms are publicly accessible]

2. **Score each clip with off-the-shelf models (zero custom training):**
   - MAA Production Quality (PQ): `pip install audiobox-aesthetics` [PROVEN — [code](https://github.com/facebookresearch/audiobox-aesthetics)]
   - MAA Content Enjoyment (CE): Same package
   - Human-CLAP similarity (given the text prompt): [LAION-AI/CLAP](https://github.com/LAION-AI/CLAP) [PROVEN]
   - MR-STFT anomaly score (vs. reference corpus): [auraloss](https://github.com/csteinmetz1/auraloss) [PROVEN]
   - SongEval model scores (if ICASSP 2026 challenge models are released; otherwise skip) [SPECULATIVE — availability]

3. **Compute distributional metrics on the full set:**
   - MAD score vs. a professional music reference corpus (subset of FMA or MUSDB) [PROVEN — [code](https://arxiv.org/abs/2503.16669)]
   - FAD (CLAP-LAION embeddings) vs. same reference [PROVEN]

**Week 2: Human evaluation and correlation**

4. **Human evaluation on Prolific:**
   - 20 participants, screened for musical experience (play an instrument OR produce music)
   - Task: Rate each clip on 3 dimensions (1-5 scale): Production Quality, Musicality, Overall Enjoyment
   - Additionally: 25 pairwise comparisons (randomly paired clips, "which sounds more professional?")
   - Cost: ~$500 (20 participants x $15/hr x ~1.5 hours)

5. **Compute correlations:**
   - Kendall's tau and Spearman's rho between each automated metric and mean human ratings
   - Per-dimension correlations (which metric predicts which dimension?)
   - Inter-rater reliability (Krippendorff's alpha)

### Success Criteria

| Outcome | Threshold | Action |
|---------|-----------|--------|
| **GREEN** | Any per-sample metric achieves tau > 0.4 with human ratings | Proceed with that metric as primary RL reward |
| **YELLOW** | Best per-sample metric achieves 0.25 < tau < 0.4 | Proceed cautiously with DPO (not online RL). Invest in reward model fine-tuning. |
| **RED** | All per-sample metrics achieve tau < 0.25 | **RL is not viable with current reward models.** Switch to pure DPO with human preference data, or pivot to non-RL enhancement (SonicMaster-style). |

### Exact Tools and Commands

```bash
# Install dependencies
pip install audiobox-aesthetics laion-clap auraloss torch torchaudio scipy

# Score with MAA (per clip)
python -c "
from audiobox_aesthetics import AudioBoxAesthetics
model = AudioBoxAesthetics()
scores = model.predict('clip_001.wav')  # Returns PQ, PC, CE, CU
"

# Score with CLAP (per clip, given text prompt)
python -c "
import laion_clap
model = laion_clap.CLAP_Module(enable_fusion=False)
model.load_ckpt()
audio_embed = model.get_audio_embedding_from_filelist(['clip_001.wav'])
text_embed = model.get_text_embedding(['upbeat jazz piano trio'])
similarity = (audio_embed @ text_embed.T).item()
"

# Compute correlations
python -c "
from scipy.stats import kendalltau, spearmanr
tau, p = kendalltau(metric_scores, human_scores)
rho, p = spearmanr(metric_scores, human_scores)
"
```

### What This Experiment Resolves

- **DA Question 4:** "What is your reward signal for RL?" -> The metric(s) that pass GREEN threshold.
- **DA Question 9:** "What does 'studio quality' mean, operationally?" -> The dimensions where automated metrics correlate with human judgments.
- **Cross-cutting evaluation attack:** "If reward is near-random, RL produces garbage." -> We find out in 2 weeks, before investing in RL infrastructure.

---

## 10. Revised Reward Stack for MIDIForge

### Tier 1: Per-Step RL Reward (pending MVE GREEN result)

| Component | Model | Source | Evidence Level |
|-----------|-------|--------|----------------|
| Musicality | SongEval-trained model (or best MVE performer) | [SongEval](https://github.com/ASLP-lab/SongEval) | [EVIDENCED] |
| Text alignment | Human-CLAP | [LAION-AI/CLAP](https://github.com/LAION-AI/CLAP) | [PROVEN] |
| Production fidelity | MAA-PQ (windowed, mean-aggregated) | [audiobox-aesthetics](https://github.com/facebookresearch/audiobox-aesthetics) | [EVIDENCED] |
| KL penalty | D_KL(pi \|\| pi_ref) | Standard | [PROVEN] |

**Hard Gates (not rewards — binary veto):**
| Gate | Implementation | Evidence Level |
|------|---------------|----------------|
| Artifact detector | MR-STFT anomaly threshold | [PROVEN] |
| Diversity floor | Batch entropy > minimum | [EVIDENCED] |

### Tier 2: Checkpoint Selection (offline, every N steps)

| Component | Tool | Evidence Level |
|-----------|------|----------------|
| MAD | MAD on reference corpus | [PROVEN] |
| GAPT discriminator | Trained on professional music | [EVIDENCED] |
| Human spot-check | 50 pairwise comparisons per checkpoint | [PROVEN] |

### Tier 3: Release Gates

| Component | Tool | Evidence Level |
|-----------|------|----------------|
| CMI-RewardBench | Standardized benchmark | [PROVEN] |
| Full human eval | 500 pairwise comparisons, 30 participants | [PROVEN] |
| LLM judge (secondary) | GPT-4o structured evaluation | [EVIDENCED] |

---

## Key References (condensed)

### Must-Use
- [MAD & MusicPrefs, 2025](https://arxiv.org/abs/2503.16669) — tau=0.62, best metric [PROVEN]
- [SongEval, 2025](https://arxiv.org/abs/2505.10793) — 5D quality, outperforms MAA [EVIDENCED]
- [CMI-RewardBench, 2026](https://arxiv.org/abs/2603.00610) — standardized benchmark [PROVEN]
- [MR-FlowDPO, 2025](https://arxiv.org/abs/2512.10264) — multi-reward DPO works [PROVEN]
- [MusicRL, 2024](https://arxiv.org/abs/2402.04229) — first music RLHF at scale [PROVEN]
- [SMART, 2025](https://arxiv.org/abs/2504.16839) — Goodhart demonstrated in music RL [PROVEN]
- [GAPT, 2025](https://arxiv.org/html/2511.17879) — discriminator mitigates reward hacking [EVIDENCED]

### Tools
- [audiobox-aesthetics](https://github.com/facebookresearch/audiobox-aesthetics) — MAA scoring
- [LAION-AI/CLAP](https://github.com/LAION-AI/CLAP) — text-audio alignment
- [auraloss](https://github.com/csteinmetz1/auraloss) — spectral losses
- [SongEval toolkit](https://github.com/ASLP-lab/SongEval) — aesthetic prediction
- [CMI-RewardBench](https://github.com/Haiwen-Xia/CMI-RewardBench) — benchmark + reward models

### Datasets
- [MusicPrefs](https://arxiv.org/abs/2503.16669) — 183k pairwise preferences
- [MusicEval](https://huggingface.co/datasets/BAAI/MusicEval) — 2,748 expert-rated clips
- [SongEval](https://huggingface.co/datasets/ASLP-lab/SongEval) — 2,399 songs, 5 dimensions
- [CMI-Pref](https://github.com/Haiwen-Xia/CMI-RewardBench) — 4,027 expert pairs + 110k pseudo
- [Cambridge Multitracks](https://www.cambridge-mt.com/ms/mtk/) — paired production stages
- [MedleyDB](https://medleydb.weebly.com/) — 122 multitracks with stems
