# Agent 2 Report: RL Strategy for MIDIForge

## Closing the AI-to-Studio Quality Gap with Reinforcement Learning

---

## Table of Contents

1. [RL for Symbolic Music: Key Systems](#1-rl-for-symbolic-music-key-systems)
2. [SMART Paper Deep Dive](#2-smart-paper-deep-dive)
3. [Reward Hacking & Mitigation (GAPT and Beyond)](#3-reward-hacking--mitigation)
4. [Action Space Design](#4-action-space-design)
5. [Offline vs Online RL](#5-offline-vs-online-rl)
6. [Multi-Agent Architectures](#6-multi-agent-architectures)
7. [Radical Ideas](#7-radical-ideas)
8. [Compute Budget](#8-compute-budget)
9. [Honest Weaknesses](#9-honest-weaknesses)

---

## 1. RL for Symbolic Music: Key Systems

### 1.1 SMART (arXiv:2504.16839, April 2025)

**Paper**: [SMART: Tuning a symbolic music generation system with an audio domain aesthetic reward](https://arxiv.org/abs/2504.16839)

- **Algorithm**: GRPO (Group Relative Policy Optimization)
- **Reward**: Meta Audiobox Aesthetics "Content Enjoyment" score (0-10 scale) on audio-rendered MIDI
- **Architecture**: Causal Transformer (Microsoft Phi-3 architecture), 4 layers, 512 hidden, 8 heads
- **Key Result**: +1.221 points improvement on 10-point listening study scale (p=0.002), 14 participants
- **Critical Finding**: Over-optimization destroys diversity. With aggressive settings (beta=0.0, 1000 iterations), outputs collapse to repetitive patterns despite high reward scores
- **Training**: Single RTX 3090, 50 minutes for 200 iterations

### 1.2 MusicRL (Google DeepMind, February 2024)

**Paper**: [MusicRL: Aligning Music Generation to Human Preferences](https://arxiv.org/abs/2402.04229) | [ICML 2024](https://proceedings.mlr.press/v235/cideron24a.html)

- **Algorithm**: RLHF (PPO-based)
- **Reward**: Dual reward — text-adherence + audio quality, designed with expert raters
- **Data**: 300,000 pairwise human preferences collected at scale
- **Three Variants**:
  - MusicRL-R: Finetuned with designed reward functions → 65% win rate over baseline
  - MusicRL-U: RLHF with user preferences → 58.6% win rate over baseline
  - MusicRL-RU: Combined approach → best overall
- **Key Insight**: Text adherence and audio quality explain only part of human preference. Subjectivity in musical appreciation is dominant — calling for deeper human involvement
- **Domain**: Audio token-level (MusicLM), not symbolic MIDI

### 1.3 RL-Duet (AAAI 2020)

**Paper**: [RL-Duet: Online Music Accompaniment Generation Using Deep Reinforcement Learning](https://arxiv.org/abs/2002.03082) | [Project Page](https://labsites.rochester.edu/air/projects/RLDuet.html)

- **Algorithm**: Deep RL (policy gradient)
- **Reward**: Learned from monophonic/polyphonic training data (not hand-crafted rules). Measures compatibility of machine note with both machine and human context
- **Action Space**: Note-level decisions (pitch, duration, timing)
- **Key Innovation**: Online generation — must respond in real-time to human input without seeing future
- **Strength**: RL enables long-term planning vs. MLE-based greedy generation, improving global coherence

### 1.4 Bach2Bach (December 2018)

**Paper**: [Bach2Bach: Generating Music Using A Deep Reinforcement Learning Approach](https://arxiv.org/abs/1812.01060)

- **Algorithm**: DQN (Deep Q-Network)
- **Architecture**: Bi-axial LSTM with pseudo-convolutional kernel
- **Problem Solved**: RNN tendency toward excessive note repetition and lack of global structure
- **Insight**: RL as MDP formulation helps escape the static distribution problem of pure deep learning, improving structural coherence in polyphonic music

### 1.5 NotaGen with CLaMP-DPO (IJCAI 2025)

**Paper**: [NotaGen: Advancing Musicality in Symbolic Music Generation](https://arxiv.org/abs/2502.18008) | [GitHub](https://github.com/ElectricAlexis/NotaGen)

- **Algorithm**: DPO (Direct Preference Optimization) with CLaMP 2 as evaluator
- **Architecture**: Pre-trained on 1.6M pieces in ABC notation, fine-tuned on ~9K high-quality classical compositions
- **Training Pipeline**: Pre-training → Fine-tuning → 3 iterations of CLaMP-DPO
- **Key Innovation**: No human annotations or predefined rewards needed — CLaMP 2 (contrastive music retrieval model) distinguishes chosen vs. rejected outputs
- **Result**: Subjective A/B tests show NotaGen outperforms baselines in musicality

### 1.6 GAPT / ReaLchords (arXiv:2511.17879, ICLR 2026)

**Paper**: [Generative Adversarial Post-Training Mitigates Reward Hacking in Live Human-AI Music Interaction](https://arxiv.org/abs/2511.17879) | [OpenReview](https://openreview.net/forum?id=FXm5U16vxD)

- **Algorithm**: PPO + adversarial discriminator (GAPT)
- **Domain**: Real-time melody-to-chord accompaniment
- Detailed in Section 3 below

### Algorithm Summary Table

| System | Algorithm | Domain | Reward Type | Year |
|--------|-----------|--------|-------------|------|
| SMART | GRPO | Symbolic MIDI | Audio aesthetic model | 2025 |
| MusicRL | PPO/RLHF | Audio tokens | Human preferences + designed rewards | 2024 |
| RL-Duet | Policy gradient | Symbolic MIDI | Learned compatibility | 2020 |
| Bach2Bach | DQN | Symbolic MIDI | Rule-based + structural | 2018 |
| NotaGen | DPO | Symbolic (ABC) | CLaMP 2 contrastive model | 2025 |
| GAPT | PPO + adversarial | Symbolic chords | Coherence + discriminator | 2025/2026 |
| SynthRL | REINFORCE | Synth params | Sound similarity | 2025 |

### Which Algorithms Work Best?

1. **GRPO**: Eliminates critic network, 50-70% less memory than PPO. Proven on symbolic music (SMART). Best for token-level generation with verifiable rewards.
2. **PPO**: Battle-tested, works with complex reward landscapes (MusicRL, GAPT). Requires critic but handles multi-objective rewards well.
3. **DPO**: Offline, computationally cheap, good for bootstrapping (NotaGen). Bounded by quality of preference data. Cannot improve beyond training distribution.
4. **REINFORCE**: Simple, effective for single-step decisions like sound matching (SynthRL). High variance for long sequences.
5. **SAC**: Theoretically ideal for continuous VSTi parameter spaces (entropy-regularized, off-policy). Not yet applied to music but strong candidate.
6. **DQN**: Historical interest (Bach2Bach). Superseded by policy gradient methods for sequence generation.

**Recommendation for MIDIForge**: DPO bootstrap → online GRPO for MIDI editing. SAC or CMA-ES for VSTi parameters.

---

## 2. SMART Paper Deep Dive

### Architecture

- **Base Model**: Causal Transformer using Microsoft Phi-3 architecture
  - 4 layers, 512 hidden size, 8 attention heads
  - Tokenized with REMI+ tokenizer
  - Pre-trained on 216,850 piano MIDI files from MetaMIDI dataset
- **Audio Rendering**: TinySoundfont renderer with Yamaha C5 Salamander-JNv5.1 soundfont
  - All audio cropped to 10 seconds (MAA model receptive field)
  - Rendering integrated directly into RL loop

### Reward Model: Meta Audiobox Aesthetics (MAA)

MAA rates audio on four dimensions (0-10 scale):

| Dimension | Description | Real Piano Score |
|-----------|-------------|-----------------|
| Production Quality | Technical clarity, fidelity, dynamics | ~6.0-6.7 |
| Production Complexity | Number of audio components | ~6.0-6.7 |
| **Content Enjoyment** | Emotional impact, subjective experience | **Selected as reward** |
| Content Usefulness | Likelihood for content creation | ~6.0-6.7 |

Calibration: Silence scores 4.53, white noise scores 3.45, real piano 6.01-6.72.

### GRPO Implementation

- **Group size**: 8 groups per iteration
- **Completions per group**: 8 (totaling 64 completions per batch)
- **KL penalty (beta)**: 0.04 (standard); 0.0 (aggressive over-optimization test)
- **Learning rate**: Linear decay from 1e-4 to 0 over 200 iterations
- **Why GRPO over PPO**: No need for separate critic network. The group-based advantage estimation normalizes rewards across completions of the same prompt, providing stable baselines without additional model parameters.

### Results

- **Listening Study**: +1.221 points on 10-point scale (p=0.002), baseline mean 4.075 → ~5.296
- **Participants**: 14 subjects, 399 observations analyzed
- **MIDI-Level Changes**:
  - Concentrated note counts (~70 notes)
  - Higher polyphony rates
  - Eliminated empty beats
  - Lower average velocities with wider velocity range
  - Expanded pitch range
  - More chromaticism (reduced scale consistency)

### Over-Optimization / Diversity Collapse

With aggressive optimization (1000 iterations, beta=0.0):
- Content Enjoyment scores increase substantially
- Average piano rolls show increasingly distinct (repetitive) patterns
- Diversity destroyed — outputs converge to similar structures
- Standard SMART (200 iterations, beta=0.04) maintains diversity while improving quality

**This is the core challenge for MIDIForge**: How to push quality without killing diversity.

### Limitations

1. **Single instrument** (piano only) — no multi-track arrangement
2. **Simple soundfont rendering** — not professional VSTi quality
3. **Small listening study** (14 participants, convenience sample from CS department)
4. **Audio-domain reward may not capture all music quality dimensions** (e.g., harmonic correctness, structural form)
5. **10-second crop** limits evaluation of long-range structure

### GRPO vs PPO for MIDIForge

| Aspect | GRPO | PPO |
|--------|------|-----|
| Memory | No critic → ~50% less | Requires critic of similar size |
| Stability | Group normalization provides natural baseline | Requires careful value function training |
| Multi-objective | Less explored | Well-proven (MusicRL, GAPT) |
| Compute | Needs multiple rollouts per prompt | Single rollout + critic forward pass |
| Best for | Single clear reward signal | Complex, multi-component rewards |

**Recommendation**: Start with GRPO for simplicity and memory efficiency. Switch to PPO if multi-objective rewards (MIDI quality + VSTi quality + arrangement coherence) prove difficult to combine into a single scalar.

---

## 3. Reward Hacking & Mitigation

### The Problem

Reward hacking occurs when RL agents find shortcuts that maximize reward without achieving the intended objective. In music:
- **Repetitive patterns** that score high on coherence metrics
- **Mode collapse** to a narrow set of "safe" outputs
- **Exploiting reward model blind spots** (e.g., sounds that trick aesthetic models but sound bad to humans)

SMART demonstrated this directly: aggressive optimization produces high aesthetic scores but destroys diversity.

### 3.1 GAPT: Generative Adversarial Post-Training

**Paper**: [arXiv:2511.17879](https://arxiv.org/abs/2511.17879) — Published at ICLR 2026

#### Core Mechanism

GAPT adds a co-evolving discriminator alongside the standard RL objective:

**Total Reward = R_coherence + R_adversarial + Rule-Based Penalties**

The discriminator D_psi classifies whether outputs come from the policy or the data distribution:
- R_adv = -log(1 - D_psi(y))
- Repetitive outputs exploiting coherence reward → easily identified by discriminator → low R_adv
- Outputs chasing realism but ignoring melody → poor coherence reward

This creates complementary pressures that prevent collapse.

#### Two-Phase Training

1. **Phase 1 (Warmup)**: Fixed-interval discriminator updates — 1 discriminator update per 5 PPO steps for 200 steps
2. **Phase 2 (Adaptive)**: Confidence-gated updates — discriminator updates only when moving average adversarial reward exceeds threshold tau=1.0. Otherwise frozen. Prevents discriminator from advancing faster than policy can optimize.

#### Coherence Reward Details

R_coherence is a self-supervised ensemble including:
- Contrastive model using InfoNCE objective measuring melody-chord embedding alignment
- Discriminative model assessing pair realism via negative sampling
- Rhythm-only variants to mitigate pitch-shift bias
- Per-episode global score averaging normalized components

#### PPO Objective

max R(x,y) - beta * D_KL(pi_theta || phi_omega) + gamma * sum(H(pi_theta))

Where phi_omega is a trained offline model conditioning on full context (KL anchor), and entropy regularization promotes diversity.

#### Results

| System | Harmony (NIC) | Diversity (Vendi) |
|--------|---------------|-------------------|
| Online MLE | 0.368 | 29.491 |
| ReaLchords (PPO only) | 0.484 | 20.968 |
| GAPT w/o adversarial | 0.476 | 20.814 |
| **GAPT** | **0.497** | **26.645** |

GAPT recovers ~60% of the diversity lost to RL optimization while maintaining or improving coherence.

**User Study** (12 expert musicians, >10 years practice):
- GAPT achieved highest mean scores on all evaluation criteria
- Significant improvements on "adaptation speed" and "perceived control/agency" (p<0.05)
- Quote: "catches my key and chord changes faster...adapts faster"

#### Why KL Alone Fails

Standard KL regularization (the default in PPO/GRPO) was insufficient for this setting. The policy can stay close to the reference in KL terms while still collapsing to a subset of high-reward outputs. The adversarial discriminator provides a distributional constraint that KL cannot.

### 3.2 Other Reward Hacking Solutions

1. **KL Penalty Tuning** (SMART): beta=0.04 with early stopping at 200 iterations. Simple but fragile — requires manual calibration.

2. **Reward Model Ensembles**: Use multiple reward models and take conservative estimates. Reduces exploitation of individual model blind spots.

3. **Constrained Optimization**: Treat diversity as a hard constraint rather than a soft penalty. E.g., require minimum Vendi Score threshold.

4. **Iterative DPO with Fresh Data**: Each DPO round generates new preference pairs from the current policy, preventing overfitting to static reward artifacts.

5. **Rule-Based Penalties** (GAPT uses these): Invalid output, silence, repetition, early stopping penalties provide hard floors against degenerate outputs.

6. **Reward Model Fine-tuning**: Periodically retrain the reward model on policy outputs to close the distribution gap.

### Recommendation for MIDIForge

**GAPT-style adversarial training is the strongest approach.** Specifically:
- Start with GRPO + KL penalty for initial training
- Add discriminator when diversity metrics begin dropping
- Use adaptive update schedule to stabilize training
- Combine with rule-based penalties for hard constraints (no silence, no excessive repetition)

---

## 4. Action Space Design

### 4.1 MIDI Editing Action Spaces

#### Option A: Token-Level Actions

**How it works**: Policy modifies individual tokens in the REMI/REMI+ sequence (pitch, velocity, duration, time-shift tokens).

- **Pros**: Directly compatible with Transformer architecture; proven in SMART and NotaGen
- **Cons**: Long sequences (100s of tokens per bar); sparse reward signal per token; difficult to make musically coherent edits
- **Best for**: End-to-end generation from scratch

#### Option B: Note-Level Actions

**How it works**: Policy operates on (pitch, velocity, onset, offset) tuples. Actions: insert/delete/modify notes.

- **Pros**: Musically interpretable; smaller action space per step; used in RL-Duet
- **Cons**: Variable-length sequences; ordering decisions required; harder to batch
- **Best for**: Interactive editing and accompaniment generation

#### Option C: Piano-Roll Patch Actions

**How it works**: Policy outputs 2D patches on the piano roll (time x pitch grid). Each action modifies a local region.

- **Pros**: Spatial locality (like image editing); natural for CNN-based policies; efficient for multi-note edits
- **Cons**: Fixed grid quantization; velocity requires separate channel; less common in literature
- **Best for**: Arrangement-level editing, multi-track operations

#### Option D: Diffusion Refinement (D3RM-inspired)

**Paper**: [D3RM: Discrete Denoising Diffusion Refinement Model](https://arxiv.org/abs/2501.05068) | [GitHub](https://github.com/hanshounsu/d3rm)

**How it works**: Start with a draft MIDI (from base model). Apply discrete diffusion to iteratively denoise/refine the piano roll. RL reward guides the denoising direction.

- **Pros**: Naturally iterative refinement; can preserve global structure while fixing local details; multi-state note representation (onset/sustain/silence)
- **Cons**: Slow inference (multiple denoising steps); harder to integrate RL reward at each step; primarily demonstrated for transcription, not generation
- **Best for**: Post-generation refinement pipeline

#### Recommendation for MIDIForge

**Hybrid approach**:
1. **Generation**: Token-level GRPO (proven by SMART) for initial MIDI generation
2. **Refinement**: Note-level RL agent for targeted edits (pitch correction, velocity adjustment, timing humanization)
3. **Future**: Piano-roll patches for arrangement-level operations (adding/removing instruments across tracks)

### 4.2 VSTi Parameter Action Spaces

VSTi plugins typically have 100-1000+ continuous parameters (oscillator frequencies, filter cutoffs, envelope shapes, effects sends, etc.). This is a fundamentally different RL problem from MIDI generation.

#### Option A: CMA-ES (Covariance Matrix Adaptation Evolution Strategy)

- **Proven**: Outperforms heuristic and gradient-based methods for synth parameter optimization
- **Population size**: Typically 10-50 individuals
- **Pros**: Handles non-convex, non-differentiable landscapes; no gradient required; robust
- **Cons**: Sample-inefficient (many evaluations needed); no transfer learning between sounds; restarts from scratch each time
- **Best for**: One-off sound matching tasks

#### Option B: Bayesian Optimization (BO)

- **Pros**: Sample-efficient for low-dimensional spaces; provides uncertainty estimates; naturally balances exploration/exploitation
- **Cons**: Scales poorly beyond ~50 dimensions; GP surrogate becomes expensive; acquisition function optimization is non-trivial
- **Best for**: Small parameter subsets (e.g., optimizing 10-20 key parameters with others fixed)

#### Option C: Full RL (SAC / PPO)

- **Pros**: Can learn transferable policies across sounds; handles high-dimensional continuous spaces; can be conditioned on target timbre
- **Cons**: Requires many training episodes; reward function design is critical; high-dimensional action spaces are notoriously hard
- **Best for**: Learning a general "sound designer" agent

#### Option D: SynthRL Approach (REINFORCE + Transformer)

**Paper**: [SynthRL: Cross-domain Synthesizer Sound Matching via Reinforcement Learning](https://www.ijcai.org/proceedings/2025/1129) (IJCAI 2025)

- **Architecture**: 2D CNN + Transformer encoder extracts features from mel spectrogram of target sound; Transformer decoder with learnable queries outputs parameter estimates via cross-attention
- **RL Algorithm**: REINFORCE with sound similarity reward
- **Key Innovation**: Reward-based prioritized experience replay; works cross-domain (in-domain and out-of-domain sounds)
- **Result**: Outperforms state-of-the-art on both in-domain and cross-domain tasks

#### Option E: Differentiable Synthesis (DDSP)

**Paper**: [DDSP: Differentiable Digital Signal Processing](https://magenta.tensorflow.org/ddsp)

- **Approach**: Replace non-differentiable VSTi with differentiable approximation; use gradient descent directly
- **Pros**: Most sample-efficient; direct optimization; strong inductive biases from DSP priors
- **Cons**: Only works for synthesizers that can be made differentiable; cannot handle arbitrary VSTi plugins
- **Best for**: Custom synthesizers built for the pipeline; not arbitrary third-party VSTi

#### Option F: Hierarchical RL for VSTi

Decompose the parameter space:
1. **High-level agent**: Selects parameter group to modify (oscillators, filters, envelopes, effects)
2. **Low-level agent**: Adjusts specific parameters within the group
3. **Reward**: Audio similarity between rendered output and target

This reduces effective dimensionality at each level and enables curriculum learning.

#### Recommendation for MIDIForge

**Two-track strategy**:

1. **For known/custom synths**: DDSP-style differentiable synthesis with direct gradient optimization
2. **For arbitrary VSTi plugins**: SynthRL-style approach (Transformer + REINFORCE), with CMA-ES as fallback for difficult cases
3. **Parameter reduction**: Use PCA or autoencoder on parameter space to find ~20-50 dimensional latent space, then optimize in latent space
4. **Transfer learning**: Train on one synth, fine-tune on others — SynthRL's cross-domain capability suggests this is viable

---

## 5. Offline vs Online RL

### 5.1 The Spectrum

| Method | Type | Data | Can Improve Beyond Data? | Compute |
|--------|------|------|--------------------------|---------|
| DPO | Offline | Static preference pairs | No | Low |
| Semi-Online DPO | Hybrid | Periodic policy rollouts | Somewhat | Medium |
| GRPO | Online | Fresh rollouts each step | Yes | Medium-High |
| PPO | Online | Fresh rollouts + critic | Yes | High |
| PPO + GAPT | Online | Fresh rollouts + discriminator | Yes | Highest |

### 5.2 DPO Bootstrapping → Online GRPO Pipeline

**Phase 1: DPO Bootstrap (Cheap)**
- Generate N completions from base model
- Score with reward model (audio aesthetics, CLaMP similarity, etc.)
- Construct preference pairs: (high-reward, low-reward) for same prompt
- Run 3-5 iterations of DPO
- **Compute**: ~2-4 GPU-hours on single A100 for moderate-size model
- **Expected improvement**: Gets 70-80% of the way to online RL performance

**Phase 2: Semi-Online DPO (Medium)**
- Every K steps, regenerate completions from current policy
- Construct fresh preference pairs
- Continue DPO training
- **Sync period**: K=50-100 is sufficient (per recent findings)
- **Compute**: ~4-8 GPU-hours, 2-3x Phase 1

**Phase 3: Online GRPO (Full)**
- Generate 8 completions per prompt, per group
- Compute rewards for all completions
- Normalize advantages within group
- Update policy with clipped objective
- **Compute**: ~8-20 GPU-hours depending on model size and iterations
- **Key bottleneck**: Audio rendering in the loop (see Section 8)

### 5.3 Compute Cost Estimates for MIDIForge

Assumptions: ~100M parameter Transformer, GRPO with 8 groups x 8 completions = 64 rollouts/step

| Phase | GPU-Hours (A100) | Wall Clock | Cost (cloud) |
|-------|-----------------|------------|--------------|
| DPO Bootstrap (3 rounds) | 2-4 | 2-4 hours | $4-8 |
| Semi-Online DPO | 4-8 | 4-8 hours | $8-16 |
| Online GRPO (200 iter) | 8-20 | 8-20 hours | $16-40 |
| GRPO + GAPT | 15-30 | 15-30 hours | $30-60 |
| Full pipeline with VSTi rendering | 30-80 | 1-3 days | $60-160 |

Note: SMART achieved results on a single RTX 3090 in 50 minutes with a small model. Scaling to production quality will require more compute but remains feasible.

### 5.4 Key Insight: Online >> Offline for Music

Recent LLM research confirms: fully online DPO and GRPO significantly outperform offline DPO. The gap is especially large when the reward landscape is complex (as it is for music quality). Semi-online DPO bridges ~80% of the gap at ~50% the compute cost.

**Recommendation**: Start with DPO bootstrap (cheap, fast validation), graduate to GRPO when the approach is validated.

---

## 6. Multi-Agent Architectures

### 6.1 Joint vs Separate Agents

**Option A: Single Monolithic Agent**
- One policy handles all decisions: MIDI generation + VSTi parameter selection + arrangement
- **Pros**: End-to-end optimization; no coordination overhead
- **Cons**: Enormous action space; difficult to train; hard to debug

**Option B: Separate Specialized Agents**
- MIDI Agent: Generates/edits note sequences per instrument
- VSTi Agent: Optimizes synthesizer parameters per track
- Arrangement Agent: Manages instrument assignment, mixing levels
- **Pros**: Each agent has manageable action space; can use different algorithms; modular development
- **Cons**: Credit assignment across agents; potential conflicts; coordination overhead

**Option C: Hierarchical RL**
- **High-level agent** (slow): Makes arrangement decisions (instrument choice, section structure, dynamics plan)
- **Mid-level agent** (medium): Generates MIDI per instrument per section
- **Low-level agent** (fast): Handles VSTi parameters and rendering details
- **Pros**: Natural decomposition; curriculum learning at each level; matches human composition process
- **Cons**: Complex training; inter-level communication design; slower convergence

### 6.2 Multi-Agent RL for Structured Music

**Paper**: [Multi-agent Reinforcement Learning for Structured Symbolic Music Generation](https://link.springer.com/chapter/10.1007/978-3-031-37616-0_5)

- Uses multi-agent structure with growing hierarchical self-organizing maps + RNNs
- Each agent responsible for one musical voice/track
- Agents learn to coordinate for polyphonic coherence

### 6.3 Recommendation for MIDIForge

**Hierarchical with separate specialization**:

```
Level 3: Arrangement Agent (slow, ~1 decision per section)
  |-- Instrument selection
  |-- Section structure (intro/verse/chorus/bridge)
  |-- Dynamic contour planning

Level 2: MIDI Agents (medium, ~1 decision per beat/note)
  |-- Per-instrument note generation/editing
  |-- Melodic coherence within track
  |-- Inter-track harmonic consistency

Level 1: VSTi Agents (fast, parallel per track)
  |-- Per-track synth parameter optimization
  |-- Mix balance (volume, pan, EQ)
  |-- Effect parameters (reverb, delay, compression)
```

**Communication**: Top-down instruction passing (arrangement agent → MIDI agents → VSTi agents) with bottom-up quality signals (rendered audio quality → arrangement decisions).

**Training Strategy**:
1. Train Level 1 (VSTi) independently on sound matching tasks
2. Train Level 2 (MIDI) with frozen Level 1, reward = audio quality after rendering
3. Train Level 3 (Arrangement) with frozen Levels 1-2, reward = full-track quality
4. Joint fine-tuning with end-to-end reward

---

## 7. Radical Ideas

### 7.1 Self-Play / Adversarial Quality Competition

**Concept**: Two MIDI generation agents compete. Agent A generates a track. Agent B must generate a higher-quality track given the same prompt. A discriminator (or human evaluators) judges. Loser's parameters are updated toward winner's.

**Inspiration**: AlphaGo's self-play; GAPT's adversarial training; GANs for music

**Implementation**:
- Population of N agents with Elo ratings
- Tournament-style evaluation each epoch
- Reward = relative ranking improvement
- Prevents mode collapse because agents must innovate to beat competitors

**Risk**: May converge to adversarial examples that exploit the judge rather than genuinely improving quality. Mitigate with diverse judging ensemble.

### 7.2 Curriculum Learning: Single Instrument → Full Arrangement

**Concept**: Progressive difficulty scaling:

```
Stage 1: Single monophonic melody (easiest)
Stage 2: Single polyphonic instrument (piano)
Stage 3: Two instruments (melody + accompaniment)
Stage 4: Small ensemble (4-5 instruments)
Stage 5: Full arrangement (10+ tracks with effects)
```

At each stage, the agent from the previous stage provides initialization.

**Why this works**:
- Each stage has a tractable action space
- Reward models can be stage-specific and progressively more sophisticated
- Mirrors how human composers learn
- Prevents the "cold start" problem of trying to learn full arrangement from scratch

**Implementation detail**: Use stage-gating — agent must achieve threshold quality at Stage N before advancing to Stage N+1. Automatic curriculum with reward-based progression.

### 7.3 Cross-Domain Transfer from Image/Robotics RL

**Concept**: Piano rolls ARE images (2D: time x pitch). Import techniques from:

- **Image inpainting RL**: Fill in missing notes, analogous to image completion
- **Robotics manipulation**: VSTi knob-turning as continuous control (SAC excels here)
- **Video prediction**: Multi-track arrangement as multi-channel video (time x pitch x instrument)
- **Diffusion RL (DDPO)**: Apply Denoising Diffusion Policy Optimization to piano roll diffusion models

**Specific transfer opportunities**:
1. **Vision Transformers for piano rolls**: ViT architecture treating piano roll patches as image patches
2. **Habitat/MuJoCo SAC → VSTi control**: Same continuous action space structure, entropy-regularized exploration
3. **DALL-E/Stable Diffusion RLHF → MIDI diffusion RLHF**: Same "generate then refine with human feedback" paradigm
4. **Robotic assembly → arrangement**: Hierarchical task decomposition for complex multi-step creative tasks

### 7.4 LLM-as-Policy for MIDI Editing

**Concept**: Use a code-generating LLM as the RL policy. Instead of outputting raw MIDI tokens, the LLM outputs MIDI editing commands:

```python
# LLM output (action):
transpose(track="piano", measures=[5,6,7,8], semitones=+2)
adjust_velocity(track="drums", range=(80, 120))
add_note(track="bass", pitch="C2", beat=1, duration=0.5)
delete_notes(track="strings", measures=[3,4], pitch_range=(60, 72))
```

**Why this is radical**:
- Leverages LLM's understanding of music theory (from text pre-training)
- Actions are interpretable and auditable
- Can incorporate natural language instructions: "make the chorus more energetic"
- RL reward trains the LLM to output better editing commands

**Inspiration**: [RL-GPT: Integrating Reinforcement Learning and Code-as-policy](https://proceedings.neurips.cc/paper_files/paper/2024/file/31f119089f702e48ecfd138c1bc82c4a-Paper-Conference.pdf) (NeurIPS 2024)

**Implementation**:
- Base: Code LLM (e.g., DeepSeek-Coder) fine-tuned on MIDI editing scripts
- RL: GRPO with audio quality reward
- Action space: Structured MIDI editing DSL (domain-specific language)
- Advantage: Reconstructing the action space is more efficient than designing the reward function (per RL-GPT findings)

### 7.5 Constitutional AI for Music Quality Principles

**Concept**: Instead of a single reward model, define a constitution of music quality principles:

```
PRINCIPLE 1: The arrangement should have clear harmonic progression
PRINCIPLE 2: Each instrument should have a distinct role in the frequency spectrum
PRINCIPLE 3: Rhythmic elements should maintain consistent groove
PRINCIPLE 4: Dynamic range should vary between sections
PRINCIPLE 5: The mix should not have frequency masking between tracks
PRINCIPLE 6: Transitions between sections should be smooth
PRINCIPLE 7: The overall energy arc should match the intended mood
```

An LLM evaluator scores generated music against each principle. The RL reward is the aggregate constitutional score.

**Why this works**:
- Decomposes subjective "quality" into specific, verifiable criteria
- Each principle can be weighted differently
- New principles can be added without retraining the reward model
- Transparent and debuggable (know exactly why something scored low)
- Can incorporate genre-specific constitutions (classical vs. EDM vs. jazz)

**Implementation**:
- Use CLaMP or MusicLM to embed generated audio
- LLM evaluator receives audio features + principles → per-principle scores
- RL policy optimizes weighted sum of principle scores
- Iterative refinement: add principles that address observed failure modes

### 7.6 Bonus: Speculative Decoding for Fast RL Rollouts

**Concept**: Use a small, fast "draft" model to generate candidate MIDI sequences, verified by a larger "oracle" model. Only sequences accepted by the oracle enter the RL reward computation.

- Speeds up rollout generation by 3-5x
- Maintains quality of large model
- Particularly valuable for GRPO which needs many rollouts (8 groups x 8 completions)

### 7.7 Bonus: Retrieval-Augmented Generation for RL

**Concept**: During RL training, the policy can "retrieve" relevant snippets from a database of high-quality MIDI. Retrieved snippets serve as additional context, reducing the generation burden and grounding outputs in proven musical patterns.

- Analogous to RAG in LLMs
- Reduces reward hacking by anchoring to real music
- Enables style transfer: retrieve from specific genre databases

---

## 8. Compute Budget

### 8.1 The Rendering Bottleneck

The fundamental bottleneck in RL for music is: **MIDI → Audio rendering is slow and not GPU-parallelizable.**

| Rendering Method | Speed (per 10s clip) | GPU-Friendly? | Quality |
|-----------------|---------------------|---------------|---------|
| Soundfont (TinySoundfont) | ~10-50ms | CPU only | Low |
| DDSP Neural Synth | ~100-500ms | Yes (GPU) | Medium |
| VSTi Plugin (CPU) | ~200-2000ms | No | High |
| VSTi Plugin (GPU Audio) | ~50-200ms (theoretical) | Emerging | High |
| Full DAW render | ~2-10s | No | Production |

**SMART's approach**: TinySoundfont at ~10-50ms per clip. 64 rollouts x 50ms = ~3.2s per iteration. 200 iterations = ~10 minutes of rendering (plus model inference).

**MIDIForge with VSTi**: If using VSTi at ~500ms per clip:
- 64 rollouts x 500ms = ~32s per iteration
- 200 iterations = ~107 minutes of rendering alone
- **This 10x slowdown is the main compute challenge**

### 8.2 GPU-Hour Estimates

| Component | Estimate | Notes |
|-----------|----------|-------|
| Base MIDI model pre-training | 50-200 A100-hours | Depends on data size, model size |
| DPO bootstrap (3 rounds) | 2-4 A100-hours | Fast, offline |
| GRPO training (MIDI only, soundfont) | 4-8 A100-hours | SMART-scale |
| GRPO training (MIDI + VSTi) | 20-80 A100-hours | Rendering bottleneck |
| VSTi parameter agent training | 10-30 A100-hours | Per synthesizer |
| GAPT discriminator training | +50% overhead | On top of base GRPO |
| Full hierarchical multi-agent | 100-300 A100-hours | All levels combined |
| **Total estimated budget** | **200-600 A100-hours** | **Full MIDIForge pipeline** |

At ~$2/A100-hour (cloud): **$400-$1,200 for full training**

### 8.3 Mitigation Strategies

1. **Proxy reward model**: Train a fast neural network to predict VSTi audio quality from MIDI features alone. Use for most RL iterations, validate with actual rendering periodically.

2. **Async rendering pipeline**: Render audio in background while policy trains on previously-rendered batches. Overlap compute and I/O.

3. **Reward model caching**: Cache reward scores for frequently-generated patterns. Avoid redundant rendering.

4. **Progressive resolution**: Start RL with low-quality rendering (soundfont), graduate to VSTi only for fine-tuning.

5. **Batch VSTi rendering**: Use headless VSTi instances in parallel across CPU cores. 32-core machine → 32 parallel renders.

6. **Differentiable proxy synth**: Train a DDSP approximation of each VSTi. Use for RL training, validate with real VSTi.

---

## 9. Honest Weaknesses

### 9.1 Fundamental Challenges

1. **Reward model quality ceiling**: All RL approaches are bounded by reward model quality. Current audio aesthetic models (Meta Audiobox Aesthetics, CLaMP) capture only a fraction of what makes music "good." The gap between model-rated quality and professional human judgment remains large.

2. **The subjectivity problem**: MusicRL's ablation studies showed that text adherence and audio quality explain only part of human preference. Much of musical appreciation is subjective, contextual, and cultural. No single reward function can capture this.

3. **Diversity-quality tradeoff**: Every RL system studied (SMART, MusicRL, GAPT) faces this. Pushing quality inevitably reduces diversity. GAPT mitigates but doesn't solve it. There's a fundamental tension between "make it better" and "make it varied."

4. **Long-range structure**: RL with local rewards struggles with global musical structure (verse-chorus-bridge form, tension-resolution arcs, thematic development). Current systems optimize within short windows (10 seconds in SMART). Extending to full songs (3-5 minutes) remains unsolved.

5. **The rendering wall**: VSTi rendering is inherently CPU-bound and sequential. This creates an irreducible bottleneck in the RL loop. No amount of GPU scaling helps until differentiable or GPU-accelerated synthesis matures.

### 9.2 What Could Make MIDIForge Fail

1. **Reward hacking at scale**: As we stack multiple agents and reward signals, the attack surface for reward hacking grows combinatorially. An arrangement agent might learn to always pick the same instruments because they consistently score well.

2. **VSTi parameter space intractability**: 1000+ continuous parameters with complex interactions. Even SAC and CMA-ES may fail to find good solutions in reasonable time for complex synths. The landscape may have too many local optima.

3. **Multi-agent instability**: Hierarchical RL systems are notoriously difficult to train. Non-stationarity (each agent's environment changes as other agents learn) can prevent convergence. Credit assignment across levels is an open problem.

4. **Evaluation gap**: We may optimize for metrics that don't correlate with professional music production quality. A track that scores 9/10 on all our metrics may still sound "AI-generated" to a trained producer. The uncanny valley of music production.

5. **Genre specificity**: A model trained primarily on classical/pop data may fail catastrophically on genres with different aesthetics (experimental electronic, jazz improvisation, world music). Each genre may need its own reward model and training pipeline.

6. **Latency for interactive use**: If MIDIForge aims for interactive/real-time use, the rendering + RL inference pipeline must complete in <100ms. Current approaches are far from this.

7. **Copyright and training data**: High-quality MIDI datasets are limited and potentially copyright-encumbered. The model may overfit to training data patterns, especially with RL pushing toward "known good" solutions.

### 9.3 Where RL for Audio Fundamentally Struggles

- **Temporal credit assignment**: Which note in a 200-note sequence caused the listener to dislike the piece? RL has poor signal-to-noise for this.
- **Compositional generalization**: RL agents don't truly understand music theory — they learn statistical patterns. Novel combinations that should work in theory may fail in practice.
- **Multi-modal reward**: A piece can be melodically good but rhythmically boring. Current reward models collapse these into a scalar, losing critical information.
- **Human-in-the-loop scaling**: The most reliable reward signal (human judgment) is expensive and slow. Surrogate models introduce systematic biases.

### 9.4 Honest Assessment

RL can meaningfully improve MIDI and audio quality from a base model — SMART and MusicRL prove this. But closing the gap to professional studio production requires solving problems that RL alone cannot: precise timbral control, long-range structural coherence, genre-appropriate aesthetics, and the ineffable quality of musical "feel." RL is a powerful tool in the MIDIForge toolbox, but it must be combined with strong base models, expert-designed heuristics, and human feedback loops to achieve production-quality results.

---

## References

### Core Papers
- **SMART**: Jonason et al. (2025). [SMART: Tuning a symbolic music generation system with an audio domain aesthetic reward](https://arxiv.org/abs/2504.16839)
- **MusicRL**: Cideron et al. (2024). [MusicRL: Aligning Music Generation to Human Preferences](https://arxiv.org/abs/2402.04229). ICML 2024.
- **RL-Duet**: Jiang et al. (2020). [RL-Duet: Online Music Accompaniment Generation Using Deep Reinforcement Learning](https://arxiv.org/abs/2002.03082). AAAI 2020.
- **Bach2Bach**: Kotecha (2018). [Bach2Bach: Generating Music Using A Deep Reinforcement Learning Approach](https://arxiv.org/abs/1812.01060)
- **NotaGen**: Wang et al. (2025). [NotaGen: Advancing Musicality in Symbolic Music Generation with Large Language Model Training Paradigms](https://arxiv.org/abs/2502.18008). IJCAI 2025.
- **GAPT**: [Generative Adversarial Post-Training Mitigates Reward Hacking in Live Human-AI Music Interaction](https://arxiv.org/abs/2511.17879). ICLR 2026.

### VSTi & Synthesis
- **SynthRL**: [SynthRL: Cross-domain Synthesizer Sound Matching via Reinforcement Learning](https://www.ijcai.org/proceedings/2025/1129). IJCAI 2025.
- **DDSP**: [DDSP: Differentiable Digital Signal Processing](https://magenta.tensorflow.org/ddsp). ICLR 2020.
- **D3RM**: [D3RM: A Discrete Denoising Diffusion Refinement Model for Piano Transcription](https://arxiv.org/abs/2501.05068). 2025.
- **DiffMoog**: [DiffMoog: A Differentiable Modular Synthesizer for Sound Matching](https://arxiv.org/html/2401.12570v1). 2024.
- Yee-King et al. [Automatic Programming of VST Sound Synthesizers Using Deep Networks and Other Techniques](https://ieeexplore.ieee.org/abstract/document/8323327/). 2018.

### RL Algorithms
- **GRPO**: [DeepSeekMath: Pushing the Limits of Mathematical Reasoning](https://arxiv.org/abs/2402.03300). 2024.
- **DPO**: Rafailov et al. [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290). NeurIPS 2023.
- **RL-GPT**: [RL-GPT: Integrating Reinforcement Learning and Code-as-policy](https://proceedings.neurips.cc/paper_files/paper/2024/file/31f119089f702e48ecfd138c1bc82c4a-Paper-Conference.pdf). NeurIPS 2024.

### Surveys & Resources
- [Enhancing Code LLMs with Reinforcement Learning in Code Generation: A Survey](https://arxiv.org/abs/2412.20367). 2024.
- [Online versus Offline RL for LLMs](https://cameronrwolfe.substack.com/p/online-rl). Cameron Wolfe. 2025.
- [Group Relative Policy Optimization (GRPO)](https://cameronrwolfe.substack.com/p/grpo). Cameron Wolfe. 2025.
- [Post-Training in 2026: GRPO, DAPO, RLVR & Beyond](https://llm-stats.com/blog/research/post-training-techniques-2026). 2026.
- [Reward Hacking in Reinforcement Learning](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/). Lilian Weng. 2024.
- [Multi-Agent Reinforcement Learning: Foundations and Modern Approaches](https://marl-book.com/). MIT Press. 2024.
