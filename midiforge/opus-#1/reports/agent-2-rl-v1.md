# Agent 2: RL Strategist Report — Reinforcement Learning for MIDIForge

**Version:** v1
**Date:** 2026-03-16
**Objective:** Use RL to iteratively improve MIDI + VSTi parameters to close the AI-to-studio quality gap.

---

## Table of Contents
1. [RL for Symbolic Music: Key Systems](#1-rl-for-symbolic-music-key-systems)
2. [SMART Paper Deep Dive](#2-smart-paper-deep-dive)
3. [Reward Hacking & Mitigation](#3-reward-hacking--mitigation)
4. [Action Space Design](#4-action-space-design)
5. [Offline vs Online RL](#5-offline-vs-online-rl)
6. [Multi-Agent Approaches](#6-multi-agent-approaches)
7. [Radical Ideas](#7-radical-ideas)
8. [Compute Budget](#8-compute-budget)
9. [Honest Weaknesses](#9-honest-weaknesses)

---

## 1. RL for Symbolic Music: Key Systems

### 1.1 SMART (2025) — GRPO + Audio Aesthetic Reward
- **Paper:** [arXiv 2504.16839](https://arxiv.org/abs/2504.16839) — Jonason, Casini, Sturm
- **Algorithm:** Group Relative Policy Optimization (GRPO)
- **Reward:** Meta Audiobox Aesthetics (MAA) "Content Enjoyment" score on rendered audio
- **Key result:** +1.22 points enjoyability (p=0.002, 14 listeners). But over-optimization causes severe diversity collapse.
- **Relevance to MIDIForge:** ★★★★★ — Directly demonstrates the MIDI→render→reward loop we need.

### 1.2 MusicRL (Google DeepMind, 2024) — RLHF for Audio
- **Paper:** [arXiv 2402.04229](https://arxiv.org/abs/2402.04229) — Cideron et al.
- **Published:** ICML 2024
- **Algorithm:** RLHF (PPO-based) on autoregressive audio token model (MusicLM)
- **Reward:** Dual reward — text-adherence + audio quality; 300K pairwise human preferences
- **Variants:** MusicRL-R (reward model only), MusicRL-U (human prefs), MusicRL-RU (combined, best)
- **Key result:** 65% preference over baseline (MusicRL-R), 58.6% (MusicRL-U)
- **Limitation:** Works on audio tokens, not symbolic MIDI. Subjective preference is hard to capture fully.
- **Relevance to MIDIForge:** ★★★★ — Proves RLHF works for music. But operates in audio domain, not symbolic.

### 1.3 NotaGen + CLaMP-DPO (2025) — DPO for Symbolic Music
- **Paper:** [arXiv 2502.18008](https://arxiv.org/abs/2502.18008) — Wang, Wu et al.
- **Repo:** [github.com/ElectricAlexis/NotaGen](https://github.com/ElectricAlexis/NotaGen)
- **Published:** IJCAI 2025
- **Algorithm:** DPO with CLaMP 2 as evaluator (no human labels needed)
- **Training pipeline:** Pre-train on 1.6M ABC notation pieces → Fine-tune on 9K classical compositions → CLaMP-DPO alignment
- **Key result:** Outperforms baselines in subjective A/B tests; enhances musicality and controllability
- **Relevance to MIDIForge:** ★★★★★ — Shows DPO works for symbolic music without human annotation. CLaMP 2 as automatic evaluator is a direct blueprint.

### 1.4 GAPT (2025) — Adversarial Post-Training for Live Music
- **Paper:** [arXiv 2511.17879](https://arxiv.org/abs/2511.17879)
- **Project:** [realchords-gapt.github.io](https://realchords-gapt.github.io/)
- **Algorithm:** PPO + adversarial discriminator (GAN-style)
- **Task:** Real-time melody→chord accompaniment
- **Key result:** Mitigates reward hacking; improves diversity, harmonic coherence, adaptation speed
- **Relevance to MIDIForge:** ★★★★ — Direct solution to our biggest RL risk (diversity collapse).

### 1.5 RL-Duet (2020) — Online Accompaniment with RL
- **Paper:** [arXiv 2002.03082](https://arxiv.org/abs/2002.03082) — Jiang et al., AAAI 2020
- **Algorithm:** Custom RL with generation agent + reward agent
- **Task:** Real-time human-machine duet improvisation
- **Key insight:** RL enables look-ahead for global coherence vs. MLE's greedy step-by-step generation
- **Relevance to MIDIForge:** ★★★ — Architecture inspiration for multi-instrument coordination.

### 1.6 Bach2Bach (2018) — Early RL for Polyphonic Music
- **Paper:** [arXiv 1812.01060](https://arxiv.org/abs/1812.01060) — Kotecha
- **Algorithm:** DQN + Bi-axial LSTM
- **Task:** Polyphonic music generation (Bach chorales)
- **Key insight:** RL addresses global structure that MLE misses
- **Relevance to MIDIForge:** ★★ — Historical; superseded by modern approaches.

### Algorithm Comparison Matrix

| Algorithm | On/Off-Policy | Critic? | Best For | Stability | Sample Efficiency |
|-----------|--------------|---------|----------|-----------|-------------------|
| **PPO** | On-policy | Yes (value net) | Audio tokens, continuous | High | Medium |
| **GRPO** | On-policy | No (group baseline) | Token-level symbolic | High | Medium-High |
| **DPO** | Offline | No | Bootstrapping, no RM needed | Very High | High (offline data) |
| **SAC** | Off-policy | Yes (twin Q) | Continuous params (VSTi) | Medium | High |
| **DQN** | Off-policy | Yes (Q-network) | Discrete actions | Medium | Medium |

**Recommendation for MIDIForge:** GRPO for MIDI token refinement (proven by SMART), DPO for bootstrapping (proven by NotaGen), SAC or CMA-ES for VSTi parameter optimization.

---

## 2. SMART Paper Deep Dive

### 2.1 Architecture
- **Base model:** Causal Transformer using Microsoft Phi-3 architecture
- **Scale:** 4 layers, hidden size 512, 8 attention heads (~small model)
- **Tokenization:** REMI+ encoding for piano MIDI
- **Training data:** 216,850 piano MIDI files from MetaMIDI dataset

### 2.2 Reward: Meta Audiobox Aesthetics (MAA)
MAA scores audio on four 1–10 dimensions:
1. **Production Quality** — technical fidelity
2. **Production Complexity** — number of audio components
3. **Content Enjoyment** — subjective quality (← **used as reward**)
4. **Content Usefulness** — suitability as source material

**Critical limitation:** MAA operates on **10-second fragments only**, so it cannot assess long-form musical structure, development, or narrative arc.

### 2.3 GRPO Implementation
- **Group size:** 8 prompts × 8 completions = 64 completions per batch
- **KL penalty:** β = 0.04 (also tested β = 0.0 for aggressive optimization)
- **Learning rate:** Linear schedule from 1×10⁻⁴ → 0 over 200 iterations
- **Temperature:** 1.0 for sampling
- **Training time:** ~50 minutes on a single NVIDIA RTX 3090

**Why GRPO over PPO?**
- GRPO eliminates the critic/value network entirely — advantage is estimated from group scores
- Saves ~50% memory (no value model to maintain)
- Large batch sizes stabilize training naturally
- Proven on LLM reasoning tasks (DeepSeek-Math: GSM8K 82.9%→88.2%)
- Originated in [DeepSeekMath (arXiv 2402.03300)](https://arxiv.org/abs/2402.03300)

### 2.4 Results
- **Listening study:** 14 participants, 399 ratings → +1.22 points enjoyability (p=0.002)
- **Low-level feature changes after GRPO:**
  - Increased note count (concentrated ~70 notes)
  - Higher polyphony rates
  - Eliminated empty beats
  - Wider pitch range, lower octave emphasis
  - Increased chromaticism
  - Lower but wider-range velocities
  - Reduced zero-velocity segments

### 2.5 Diversity Collapse (Critical Finding)
At 1000 iterations with β=0.0:
- Average piano rolls show increasingly homogenized patterns
- Higher MAA scores but dramatically reduced diversity
- This is textbook **reward hacking** — the model finds a narrow "sweet spot" in the reward landscape

**Implication for MIDIForge:** We MUST solve diversity collapse before deploying RL at scale. See Section 3.

### 2.6 Limitations
1. 10-second MAA window misses long-form structure
2. Single instrument (piano) only
3. Small model (4 layers) — unclear if findings scale
4. 14-person listening study is statistically weak
5. No comparison to PPO, DPO, or other RL methods
6. Carbon footprint reported but efficiency not optimized

---

## 3. Reward Hacking & Mitigation

### 3.1 The Problem
Reward hacking occurs when the RL agent finds shortcuts to maximize reward without genuinely improving quality. In music:
- Repetitive, predictable patterns that score well on automatic metrics
- Mode collapse to a narrow "optimal" style
- Exploiting reward model blind spots (e.g., 10-second fragments)

SMART demonstrated this clearly: aggressive optimization (β=0.0, 1000 iterations) yields high reward scores but homogenized, unmusical output.

### 3.2 GAPT: Generative Adversarial Post-Training
- **Paper:** [arXiv 2511.17879](https://arxiv.org/abs/2511.17879)
- **Core idea:** Train a discriminator alongside the RL policy
  - Discriminator distinguishes policy-generated sequences from real data
  - Policy must maximize BOTH coherence reward AND discriminator score
  - Discriminator co-evolves as policy improves → moving target prevents collapse
- **Results:** Improved diversity + harmonic coherence + adaptation speed + perceived agency
- **Application:** Melody-to-chord accompaniment in live jamming

### 3.3 Other Mitigation Strategies

| Strategy | Mechanism | Proven In | Complexity |
|----------|-----------|-----------|------------|
| **KL penalty** (β > 0) | Penalize deviation from reference policy | SMART, RLHF | Low |
| **GAPT discriminator** | Adversarial diversity enforcement | GAPT paper | Medium |
| **Early stopping** | Stop before over-optimization | SMART (200 vs 1000 iters) | Low |
| **Reward ensemble** | Multiple reward models, take min/mean | LLM alignment lit | Medium |
| **Constrained optimization** | Hard constraints on diversity metrics | Theoretical | High |
| **Process rewards** | Reward intermediate steps, not just output | CESAR (audio reasoning) | High |
| **DPO bootstrapping** | Offline preference data to initialize | NotaGen CLaMP-DPO | Low |

### 3.4 Recommended Approach for MIDIForge
1. **Bootstrap with DPO** (CLaMP-DPO style) — safe, offline, no reward hacking
2. **Transition to GRPO** with moderate KL penalty (β=0.04) for online improvement
3. **Add GAPT discriminator** if diversity drops below threshold
4. **Multi-dimensional reward** — don't optimize a single scalar; combine:
   - Audio aesthetics (MAA-style)
   - Music-theoretic validity (key adherence, voice leading)
   - Diversity penalty (self-BLEU, distinct-n on token sequences)
   - Reference similarity (for style matching)

---

## 4. Action Space Design

### 4.1 MIDI Editing Action Space

#### Option A: Token-Level Actions (Recommended for MIDIForge)
- **Description:** RL agent operates on REMI/REMI+ token sequences, choosing next-token or editing existing tokens
- **Proven by:** SMART (GRPO on REMI+ tokens), NotaGen (DPO on ABC notation tokens)
- **Pros:** Directly compatible with Transformer language models; well-understood
- **Cons:** High-dimensional action space; long sequences for complex pieces
- **Action space size:** Vocabulary size (~300-1000 tokens)

#### Option B: Note-Level Actions
- **Description:** Actions are (pitch, onset, duration, velocity) tuples
- **Proven by:** RL-Duet, Bach2Bach
- **Pros:** Musically interpretable; lower dimensionality
- **Cons:** Variable-length action sequences; harder to batch

#### Option C: Piano-Roll Patch Actions
- **Description:** Edit 2D piano-roll grids (time × pitch) in local patches
- **Inspiration:** Image editing RL, D3RM-style diffusion on piano rolls
- **D3RM paper:** [arXiv 2501.05068](https://arxiv.org/abs/2501.05068) — Discrete denoising diffusion for piano transcription
- **Pros:** Spatial locality; good for iterative refinement
- **Cons:** Fixed resolution; loses expressive timing/velocity nuance

#### Option D: Diffusion Refinement
- **Description:** Use diffusion model to iteratively denoise/refine MIDI piano rolls
- **Inspiration:** D3RM (piano transcription), DDPM for symbolic music
- **Pros:** Natural iterative refinement; can combine with RL guidance
- **Cons:** Slow inference; harder to integrate with RL reward signals

**Recommendation:** Token-level (Option A) for generation, Piano-roll patches (Option C) for post-hoc refinement.

### 4.2 VSTi Parameter Action Space

VSTi synthesizers have 100–1000+ continuous parameters (oscillator frequencies, filter cutoffs, envelope shapes, effects sends, etc.). This is a fundamentally different optimization problem from discrete MIDI editing.

#### Option A: CMA-ES (Covariance Matrix Adaptation Evolution Strategy)
- **Type:** Black-box evolutionary optimization
- **Strengths:** Handles non-convex, non-separable, ill-conditioned, multi-modal objective functions; no gradients needed
- **Weaknesses:** Sample-inefficient for >100 dimensions; each sample requires audio rendering
- **Proven for:** Synthesizer parameter estimation, sound matching
- **Cost:** ~100-1000 evaluations per optimization run

#### Option B: Bayesian Optimization (BO)
- **Type:** Model-based sequential optimization with Gaussian Process surrogate
- **Strengths:** Sample-efficient; naturally handles uncertainty; good for expensive evaluations
- **Weaknesses:** Scales poorly beyond ~50 dimensions; GP inference becomes expensive
- **Proven for:** Audio effect parameter tuning, reverb matching
- **Cost:** ~50-200 evaluations per optimization run

#### Option C: Full RL (SAC/PPO)
- **Type:** Learned policy for continuous parameter selection
- **Strengths:** Amortized — once trained, instant inference; can learn conditional mappings (genre→params)
- **Weaknesses:** Requires massive training data; each training step needs audio rendering; unstable in high dimensions
- **Algorithm:** SAC (Soft Actor-Critic) — best for continuous action spaces, entropy regularization encourages exploration
- **Cost:** 10K-100K+ training episodes

#### Option D: Hybrid — Neural Surrogate + BO/CMA-ES
- **Description:** Train a neural network to predict audio quality from VSTi params (surrogate model), then optimize with BO or CMA-ES on the surrogate
- **Strengths:** Dramatically reduces rendering calls; can pre-train on large parameter sweeps
- **Weaknesses:** Surrogate accuracy limits optimization quality
- **References:** [Sound2Synth (KAIST)](https://mac.kaist.ac.kr/synth_parameter_estimation/synth_parameter_estimation.html), [Renderman VSTi host](https://gist.github.com/alessandrostone/19b5ae51a24e1dfd643be01d3c0d4653)

**Recommendation for MIDIForge:**
1. **Phase 1:** CMA-ES for per-track VSTi optimization (proven, simple)
2. **Phase 2:** Train neural surrogate from Phase 1 data → BO on surrogate
3. **Phase 3:** Full RL (SAC) with pre-trained surrogate as reward, if amortized inference is needed

---

## 5. Offline vs Online RL

### 5.1 The Pipeline: DPO Bootstrap → Online GRPO

**Stage 1: Offline DPO (Bootstrap)**
- Collect preference pairs: generate N samples per prompt, rank by automatic evaluator (CLaMP 2 or MAA)
- Train DPO on these pairs — no reward model needed, no online generation
- **Compute:** ~8 A100 GPUs, 300 steps on 9.6K preference pairs (from LLM alignment literature)
- **Estimated time:** 1-4 hours
- **Expected improvement:** 5-10% quality lift (NotaGen showed meaningful gains)

**Stage 2: Online GRPO (Refinement)**
- Use Stage 1 model as starting policy
- Generate groups of completions, score with reward model, update with GRPO
- **Compute:** Single RTX 3090, 50 minutes for 200 iterations (SMART)
- **Expected improvement:** Additional 5-15% quality lift, but watch for diversity collapse

**Stage 3: GAPT (Stabilization)**
- Add adversarial discriminator to prevent over-optimization
- Continue online training with composite reward (coherence + discriminator)
- **Compute:** ~2× Stage 2 (discriminator adds overhead)

### 5.2 Key Insight: Offline > Online for Stability

Recent LLM alignment research confirms:
- **Offline DPO** is stable but suboptimal
- **Fully online DPO/GRPO** outperforms offline but risks instability
- **Semi-online DPO** (sync less frequently) bridges the gap with better efficiency
- DPO implicit rewards can bootstrap iterative improvement ("DPO bootstrapping")

Reference: [Bootstrapping Language Models with DPO Implicit Rewards (ICLR 2025)](https://openreview.net/forum?id=dliIIodM6b)

### 5.3 Compute Cost Estimates for MIDIForge

| Stage | Hardware | Time | GPU-Hours | Notes |
|-------|----------|------|-----------|-------|
| DPO Bootstrap | 8× A100 | 2-4h | 16-32 | One-time offline |
| GRPO Fine-tune | 1× RTX 3090 | 1-2h | 1-2 | Per instrument/style |
| GAPT Training | 1× RTX 3090 | 2-4h | 2-4 | If needed |
| Audio Rendering | CPU/GPU | Variable | See §8 | The real bottleneck |
| **Total per model** | Mixed | ~8-12h | ~20-40 | Excluding rendering |

---

## 6. Multi-Agent Approaches

### 6.1 Joint vs Separate Agents

**Option A: Single Monolithic Agent**
- One model handles all tracks (melody, harmony, bass, drums, VSTi params)
- **Pro:** End-to-end optimization; can learn cross-track dependencies
- **Con:** Massive action space; slow training; hard to debug

**Option B: Separate Per-Track Agents (Recommended)**
- Independent agents for melody, harmony, bass, drums, each VSTi
- **Pro:** Parallel training; modular; can specialize
- **Con:** No cross-track coordination; may produce incoherent ensembles
- **Reference:** [Multi-agent RL for Structured Symbolic Music (Dadman et al., 2023)](https://link.springer.com/chapter/10.1007/978-3-031-37616-0_5)

**Option C: Hierarchical RL**
- High-level "conductor" agent sets goals (key, tempo, energy, style)
- Low-level agents execute per-track within constraints
- **Pro:** Best of both worlds; musically natural (composer → arranger → performer)
- **Con:** Complex; hierarchical RL is notoriously hard to train
- **Reference:** [CoComposer (2025)](https://arxiv.org/html/2509.00132v1) — 5 LLM agents: Leader, Melody, Accompaniment, Revision, Review

### 6.2 Recommended Architecture for MIDIForge

```
┌──────────────────────────────────┐
│  CONDUCTOR AGENT (High-Level RL) │
│  Sets: key, tempo, energy curve, │
│        instrumentation, style    │
└──────┬───────────┬───────────┬───┘
       │           │           │
  ┌────▼───┐  ┌───▼────┐  ┌──▼─────┐
  │ MELODY  │  │HARMONY │  │ RHYTHM │  ... per track
  │ Agent   │  │ Agent  │  │ Agent  │
  │ (GRPO)  │  │ (GRPO) │  │ (GRPO) │
  └────┬────┘  └───┬────┘  └──┬─────┘
       │           │           │
  ┌────▼───┐  ┌───▼────┐  ┌──▼─────┐
  │ VSTi   │  │ VSTi   │  │ VSTi   │  ... per track
  │ Params │  │ Params │  │ Params │
  │(CMA-ES)│  │(CMA-ES)│  │(CMA-ES)│
  └────┬────┘  └───┬────┘  └──┬─────┘
       │           │           │
       └───────────┼───────────┘
                   │
            ┌──────▼──────┐
            │   RENDER    │
            │   ENGINE    │
            │ (VSTi Host) │
            └──────┬──────┘
                   │
            ┌──────▼──────┐
            │   REWARD    │
            │   MODEL     │
            │ (MAA+CLaMP) │
            └─────────────┘
```

### 6.3 Communication Protocol
- **Top-down:** Conductor sends constraints (key signature, chord progression outline, energy profile)
- **Bottom-up:** Track agents return quality scores and constraint violations
- **Lateral:** Adjacent tracks can share state (e.g., bass agent sees harmony agent output)
- **Training:** Train track agents independently first, then train conductor with frozen track agents, then fine-tune jointly

---

## 7. Radical Ideas

### 7.1 Self-Play / Adversarial Quality Competition
- **Concept:** Two music generators compete — a "critic" generator tries to produce music that exposes the weakness of the other's output (e.g., in a blind A/B test)
- **Mechanism:** Winner gets positive reward, loser gets negative. Both improve through self-play.
- **Precedent:** [Self-playing Adversarial Language Game (NeurIPS 2024)](https://arxiv.org/html/2404.10642v1) — LLM reasoning improves uniformly through self-play
- **For MIDIForge:** Generator A produces a track; Generator B produces a "better" version; human or automatic judge picks winner. Both update. Continuous quality ratchet.
- **Risk:** Convergence to narrow "winning" style. Mitigation: population-based training with diverse styles.

### 7.2 Curriculum Learning: Single Instrument → Full Arrangement
- **Concept:** Train progressively: monophonic melody → harmonized melody → rhythm section → full arrangement → VSTi params → full mix
- **Precedent:** [Curriculum Learning for RL Domains (JMLR)](https://jmlr.org/papers/volume21/20-212/20-212.pdf), [Lilian Weng's survey](https://lilianweng.github.io/posts/2020-01-29-curriculum-rl/)
- **For MIDIForge:**
  - **Level 1:** Single piano track, optimize for MAA Content Enjoyment
  - **Level 2:** Melody + accompaniment, optimize for harmonic coherence
  - **Level 3:** Full multi-track MIDI, optimize for arrangement quality
  - **Level 4:** Full MIDI + VSTi rendering, optimize for production quality
  - **Level 5:** Genre-conditional generation across styles
- **Benefit:** Each level provides a warm start for the next; avoids the curse of joint optimization.

### 7.3 Cross-Domain Transfer from Image/Robotics RL
- **Concept:** RL techniques from image generation (DPOK, DDPO for diffusion) and robotics (hierarchical planning, sim-to-real) may transfer to music
- **Specific transfers:**
  - **DDPO (Denoising Diffusion Policy Optimization):** Treats diffusion denoising steps as RL actions. Apply to piano-roll diffusion models.
  - **Sim-to-real gap (robotics):** Analogous to MIDI-to-rendered-audio gap. Techniques: domain randomization, progressive fine-tuning.
  - **Reward shaping from robotics:** Potential-based reward shaping to guide exploration without changing optimal policy.
- **Reference:** [Zero-shot Cross-modal Transfer of RL (RLC 2024)](https://rlj.cs.umass.edu/2024/papers/RLJ_RLC_2024_170.pdf)
- **Risk:** Music is fundamentally different from images/robots; transfer may be shallow.

### 7.4 LLM-as-Policy for MIDI Editing
- **Concept:** Use an LLM (GPT-4, Claude) as the RL policy — it reads a MIDI representation (ABC notation, text-encoded REMI) and outputs edits
- **Precedent:**
  - [RL-GPT (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/file/31f119089f702e48ecfd138c1bc82c4a-Paper-Conference.pdf) — integrates RL + code-as-policy
  - [RLEF (ICML 2025)](https://openreview.net/forum?id=zPPy79qKWe) — RL with execution feedback for code LLMs
  - NotaGen already uses LLM paradigm (Transformer on ABC notation)
- **For MIDIForge:** LLM reads current MIDI in ABC notation + quality feedback → outputs specific edits (change note X, add chord Y). RL rewards successful edits.
- **Advantage:** LLMs have music knowledge from pre-training; can leverage chain-of-thought reasoning about music theory.
- **Risk:** Slow inference; token-level MIDI editing may be inefficient; LLMs may hallucinate invalid MIDI.

### 7.5 Constitutional AI for Music Quality Principles
- **Concept:** Define a "music constitution" — a set of principles for quality (e.g., "voices should have independent melodic contour," "avoid parallel fifths," "dynamic range should vary across sections") and use it for RLAIF (RL from AI feedback)
- **Precedent:** [Constitutional AI (Anthropic, 2022)](https://arxiv.org/abs/2212.08073) — principles-based self-critique and revision
- **For MIDIForge:**
  1. Generate MIDI output
  2. LLM self-critiques against music constitution principles
  3. LLM revises output
  4. Fine-tune on (original, revised) pairs via DPO
  5. Optionally: RL phase with constitution-guided reward
- **Sample constitution principles:**
  - "Each instrument should have a clear role (melody, harmony, bass, rhythm)"
  - "Harmonic progressions should resolve tension appropriately"
  - "Dynamic range should reflect the emotional arc of the piece"
  - "Avoid excessive repetition of identical phrases beyond 4 bars"
  - "Voice leading should minimize unnecessary large intervals"
- **Advantage:** No human labels needed; principles are interpretable and adjustable.
- **Risk:** LLM may not reliably evaluate music quality from symbolic representations alone.

### 7.6 (Bonus) Render-in-the-Loop with Differentiable Synthesis
- **Concept:** Replace black-box VSTi rendering with differentiable synthesizers (DDSP-style). Enables gradient-based optimization of VSTi params directly through the rendered audio.
- **Reference:** [DDSP-VST (Google Magenta)](https://magenta.withgoogle.com/ddsp-vst-blog), [github.com/magenta/ddsp-vst](https://github.com/magenta/ddsp-vst)
- **For MIDIForge:** If we can approximate VSTi behavior with a differentiable model, we can backpropagate from audio quality metrics through the renderer to MIDI/VSTi params.
- **Risk:** Differentiable synths are limited to simple timbres; commercial VSTi are far more complex.

### 7.7 (Bonus) Population-Based Training (PBT) for Style Diversity
- **Concept:** Train a population of RL agents simultaneously, each exploring different style niches. Periodically copy weights from high-performing agents and perturb hyperparameters.
- **Precedent:** PBT (Jaderberg et al., 2017) for game-playing agents
- **For MIDIForge:** Maintain 16-32 agent variants, each optimizing for different genre/style targets. Cross-pollinate successful strategies.
- **Benefit:** Natural defense against mode collapse; produces diverse style library.

---

## 8. Compute Budget

### 8.1 RL Training Compute

| Component | Hardware | Time | GPU-Hours |
|-----------|----------|------|-----------|
| Base model pre-training (1.6M MIDI files) | 8× A100 | 24-48h | 192-384 |
| DPO bootstrap (9.6K preference pairs) | 8× A100 | 2-4h | 16-32 |
| GRPO fine-tune per style | 1× RTX 3090 | 1-2h | 1-2 |
| GAPT discriminator training | 1× RTX 3090 | 2-4h | 2-4 |
| VSTi CMA-ES optimization (per track) | 1× CPU | 1-4h | ~0 (CPU) |
| **Total minimum viable pipeline** | Mixed | ~30-60h | ~210-420 |

### 8.2 The Rendering Bottleneck (Critical)

**This is the #1 compute bottleneck for MIDIForge.**

Every RL training step that uses audio-domain rewards requires:
1. Generate MIDI from policy
2. Render MIDI through VSTi to audio
3. Score audio with reward model
4. Update policy

**Rendering cost analysis:**
- Typical VSTi rendering: 0.5-5× real-time on CPU (a 30-second clip takes 6-150 seconds)
- With GRPO (8 prompts × 8 completions): 64 renders per training step
- 200 training steps: 12,800 renders
- At 30 seconds per clip, 2× real-time rendering: ~107 hours of rendering for a single training run!

**Mitigation strategies:**
1. **Parallel rendering:** Distribute across CPU cores (embarrassingly parallel)
2. **Short clips:** Render 10-second fragments (like SMART's MAA window) — 3× faster
3. **Neural surrogate renderer:** Train a model to predict audio features from MIDI+VSTi params, bypassing actual rendering for most training steps
4. **Render caching:** Cache renders of common patterns; only re-render changed portions
5. **Differentiable synthesis (DDSP):** If applicable, eliminate rendering entirely
6. **GPU rendering:** Some VSTi can leverage GPU — [Realtime GPU Audio (ACM Queue)](https://queue.acm.org/detail.cfm?id=2484010)

### 8.3 Realistic End-to-End Budget

For a production MIDIForge system targeting 5 genres × 4 instruments:

| Phase | GPU-Hours | Wall-Clock (8× A100) | Cost (@$2/GPU-hr) |
|-------|-----------|----------------------|---------------------|
| Pre-training | 300 | 2 days | $600 |
| DPO bootstrap | 30 | 4 hours | $60 |
| GRPO fine-tune (20 variants) | 40 | 5 hours | $80 |
| Audio rendering (for training) | 200* | 1 day (parallel CPU) | $100* |
| Evaluation & iteration (3 rounds) | 150 | 1 day | $300 |
| **Total** | **~720** | **~5 days** | **~$1,140** |

*Audio rendering on CPU, estimated at $0.50/CPU-hr

---

## 9. Honest Weaknesses

### 9.1 Where RL for Audio Fundamentally Struggles

1. **Reward specification is the core problem.** Music quality is deeply subjective. No automatic metric perfectly captures what humans value. MAA operates on 10-second windows and misses structure. CLaMP captures style but not emotional impact. Every automatic reward is a proxy, and Goodhart's Law applies: "When a measure becomes a target, it ceases to be a good measure."

2. **Diversity collapse is nearly inevitable.** Every RL method that optimizes a scalar reward will eventually mode-collapse. SMART showed this clearly. GAPT helps but adds complexity. The fundamental tension between optimization and diversity has no clean solution.

3. **The rendering bottleneck is severe.** If reward signals require audio rendering, training is dominated by synthesis time. Neural surrogates introduce additional approximation error. This is a hard engineering problem.

4. **Long-form structure is unsolved.** Current methods work on 10-30 second fragments. Full songs (3-5 minutes) require coherent long-range structure — development, recapitulation, dynamic arcs. No RL method has convincingly demonstrated this.

5. **Multi-track coordination is exponentially harder.** Going from single-instrument to full arrangement multiplies the action space and introduces complex inter-track dependencies. Hierarchical RL is theoretically appealing but practically brittle.

6. **Evaluation is unreliable.** Small listening studies (14 people in SMART) are noisy. Large-scale preference collection (300K in MusicRL) is expensive. Automatic metrics don't correlate well with human judgment. We may not know if we're improving.

### 9.2 What Could Make MIDIForge Fail

1. **Reward model inadequacy:** If MAA/CLaMP scores don't correlate with actual production quality, all RL training optimizes the wrong thing.

2. **VSTi complexity:** Commercial VSTi (Kontakt, Serum, Omnisphere) have thousands of interacting parameters. The search space may be intractable for any optimization method.

3. **The "uncanny valley" of AI music:** RL might improve measurable metrics while producing music that sounds technically correct but emotionally hollow — "perfect" but lifeless.

4. **Rendering infrastructure:** Building a reliable, fast VSTi rendering pipeline at training scale is a significant engineering challenge. Plugin crashes, licensing issues, platform dependencies.

5. **Generalization:** RL models trained on specific genres/instruments may not generalize. Each new target may require expensive retraining.

6. **Human preference drift:** What sounds "good" changes over time and across audiences. Static reward models become stale.

7. **Copyright/legal risk:** RL-optimized models that produce output too similar to training data face legal exposure, and RL optimization can amplify memorization.

### 9.3 Honest Assessment of Feasibility

| Aspect | Feasibility | Confidence |
|--------|------------|------------|
| GRPO for single-instrument MIDI improvement | High | 90% — SMART proved it |
| DPO bootstrap for initial alignment | High | 85% — NotaGen proved it |
| Multi-instrument coordination via hierarchical RL | Medium | 50% — Theoretically sound, practically unproven |
| VSTi parameter optimization via CMA-ES | Medium-High | 75% — Proven for simple synths, unclear for complex |
| Full pipeline: MIDI + VSTi + mix quality | Low-Medium | 35% — Too many moving parts; no one has done this end-to-end |
| Matching human producer quality | Low | 15% — The gap is not just technical; it's artistic judgment |

---

## Key References

1. SMART: [arXiv 2504.16839](https://arxiv.org/abs/2504.16839) — Jonason, Casini, Sturm (2025)
2. MusicRL: [arXiv 2402.04229](https://arxiv.org/abs/2402.04229) — Cideron et al., ICML 2024
3. NotaGen + CLaMP-DPO: [arXiv 2502.18008](https://arxiv.org/abs/2502.18008) — Wang, Wu et al., IJCAI 2025
4. GAPT: [arXiv 2511.17879](https://arxiv.org/abs/2511.17879) — (2025)
5. RL-Duet: [arXiv 2002.03082](https://arxiv.org/abs/2002.03082) — Jiang et al., AAAI 2020
6. Bach2Bach: [arXiv 1812.01060](https://arxiv.org/abs/1812.01060) — Kotecha (2018)
7. DeepSeekMath (GRPO): [arXiv 2402.03300](https://arxiv.org/abs/2402.03300) — (2024)
8. Constitutional AI: [arXiv 2212.08073](https://arxiv.org/abs/2212.08073) — Bai et al. (2022)
9. DDSP-VST: [magenta.withgoogle.com/ddsp-vst-blog](https://magenta.withgoogle.com/ddsp-vst-blog)
10. DPO Bootstrapping: [ICLR 2025](https://openreview.net/forum?id=dliIIodM6b)
11. Multi-agent RL for Music: [Springer 2023](https://link.springer.com/chapter/10.1007/978-3-031-37616-0_5)
12. CoComposer: [arXiv 2509.00132](https://arxiv.org/html/2509.00132v1)
13. D3RM: [arXiv 2501.05068](https://arxiv.org/abs/2501.05068)
14. Hallucination-Free Music (DPO/PPO/GRPO comparison): [arXiv 2508.05011](https://arxiv.org/abs/2508.05011)
15. Self-playing Adversarial Language Game: [NeurIPS 2024](https://arxiv.org/html/2404.10642v1)
16. Curriculum Learning for RL: [JMLR](https://jmlr.org/papers/volume21/20-212/20-212.pdf)
17. Reward Hacking Survey: [Lilian Weng](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/)
18. Sound2Synth / Synth Parameter Estimation: [KAIST](https://mac.kaist.ac.kr/synth_parameter_estimation/synth_parameter_estimation.html)
19. Realtime GPU Audio: [ACM Queue](https://queue.acm.org/detail.cfm?id=2484010)
20. GRPO Survey: [Cameron Wolfe](https://cameronrwolfe.substack.com/p/grpo)

---

*Report compiled by Agent 2 (RL Strategist) for the MIDIForge research initiative.*
