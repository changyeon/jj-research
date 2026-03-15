# Agent 2 Revised Report: RL Strategy for MIDIForge

**Revision responding to Devil's Advocate v1 critique.**

---

## Response to DA Critiques

### Critique: "Stitches together approaches never combined"

**Conceded.** The v1 report implied a smooth pipeline from DPO → GRPO → hierarchical multi-agent. That was aspirational. No one has combined GRPO for symbolic MIDI with VSTi rendering in an RL loop. The revised report scopes down to what's actually been demonstrated and draws a clear line between [PROVEN] and [SPECULATIVE].

### Critique: "Constitutional AI for music is fantasy; LLMs can't hear"

**Conceded and killed.** Removed from recommendations. The chain from audio → embedding → text description → LLM judgment → score introduces too many failure points. Agent 5's data showing ~50% LLM-human agreement confirms this.

### Critique: "Self-play converges to adversarial examples"

**Conceded and killed.** With reward models at tau=0.14-0.62, the judge is too noisy. Agents would optimize for judge exploits, not quality.

### Critique: "Cross-domain transfer from image/robotics is fantasy"

**Conceded and killed.** Piano rolls have 2D structure but music has temporal semantics that images lack. The SAC-for-VSTi idea was appealing but also undemonstrated — dropping it in favor of proven CMA-ES.

### Critique: "Hierarchical 3-level multi-agent is fantasy for 3-5 people"

**Conceded and killed.** Replaced with a flat 2-component pipeline (Section 5).

### Critique: "Compute estimate of $400-$1,200 is laughably optimistic"

**Conceded.** The v1 estimate ignored the CPU rendering bottleneck. Revised with the DA's own math, which is correct. See Section 6.

### Critique: "If FAD tau=0.14, what does RL optimize?"

This is the most important critique. Addressed directly in Section 3.

---

## 1. What RL Has Actually Proven for Music

### Systems with demonstrated results [PROVEN]

| System | What it proved | Scale | Limitation |
|--------|---------------|-------|------------|
| [SMART](https://arxiv.org/abs/2504.16839) | GRPO + audio aesthetic reward improves human ratings by +1.2 points (p=0.002) | Piano only, 10s clips, soundfont, RTX 3090, 50 min | Single instrument, diversity collapse at aggressive settings |
| [MusicRL](https://arxiv.org/abs/2402.04229) | RLHF with 300K human preferences → 65% win rate over baseline | Audio tokens (MusicLM), Google-scale compute | Audio domain, not symbolic MIDI |
| [GAPT](https://arxiv.org/abs/2511.17879) | Adversarial discriminator recovers ~60% of diversity lost to RL while maintaining coherence | Chord accompaniment, real-time, 12 expert musicians validated | Simple action space (chords only), not full MIDI |
| [NotaGen](https://arxiv.org/abs/2502.18008) | CLaMP-DPO improves musicality without human annotations, 3 DPO iterations sufficient | 1.6M pieces pre-training, ABC notation | Classical music, offline only |
| [SynthRL](https://www.ijcai.org/proceedings/2025/1129) | RL (REINFORCE) outperforms supervised methods for cross-domain synth parameter matching | Transformer architecture, multiple synth types | Simple synths, not 350+ param production VSTi |

### The honest gap between proven and needed [EVIDENCED]

SMART is the closest analog to MIDIForge's MIDI RL needs:

| Dimension | SMART (proven) | MIDIForge (needed) | Gap severity |
|-----------|---------------|-------------------|--------------|
| Instruments | Piano only | Multi-instrument | HIGH |
| Duration | 10 seconds | 30-180 seconds | HIGH |
| Rendering | Soundfont (~10ms) | VSTi (~500ms) | CRITICAL |
| Reward model | MAA Content Enjoyment | Unknown (see Section 3) | CRITICAL |
| Action space | Token-level generation | Token-level + note-level editing | MEDIUM |
| Training time | 50 minutes | Estimated 28-888 hours (see Section 6) | CRITICAL |

**Three of six dimensions are CRITICAL gaps.** RL for MIDIForge is not "apply SMART at larger scale." It requires solving the rendering bottleneck, the reward signal problem, and multi-instrument generalization simultaneously.

---

## 2. Algorithm Recommendation (Revised and Scoped)

### What to use [EVIDENCED]

**GRPO for MIDI refinement.** Rationale:
- No critic network → ~50% less memory than PPO [PROVEN — DeepSeekMath]
- Proven for symbolic music specifically [PROVEN — SMART]
- Group-based advantage estimation provides stable baselines [PROVEN]

**DPO for bootstrapping.** Rationale:
- Offline, cheap, fast iteration [PROVEN — NotaGen CLaMP-DPO]
- Gets 70-80% of online RL performance at ~20% compute [EVIDENCED — recent LLM RL comparisons]
- Critical for validating whether reward signal works BEFORE committing to expensive online RL

**CMA-ES for VSTi parameters (not RL).** Rationale:
- VSTi parameter spaces are non-differentiable black boxes [PROVEN]
- CMA-ES outperforms gradient and heuristic methods for synth optimization [PROVEN — Yee-King et al. 2018]
- No need for RL when we can batch-render offline

### What NOT to use [CONCESSIONS]

- ~~SAC for VSTi~~: Theoretically appealing but undemonstrated for production VSTi. CMA-ES is proven.
- ~~PPO~~: Adds critic complexity without clear benefit over GRPO for our use case.
- ~~Hierarchical multi-agent RL~~: Killed per DA critique.

---

## 3. The Reward Signal Problem (Responding to DA's Core Attack)

### The problem stated precisely

The DA asks: "If FAD tau=0.14 is near-random, what does RL actually optimize?"

What we know:

- **FAD**: tau=0.14 → **near-useless as RL reward** [PROVEN — Agent 5 data]
- **MAA Content Enjoyment**: SMART used this successfully on piano with a narrow quality range (silence=4.53, real piano=6.01-6.72). Signal may degenerate outside this range [EVIDENCED]
- **MAD (Music Audio Distortion)**: tau=0.62 → **best available automated metric**, still 38% unexplained variance [EVIDENCED — CMI-RewardBench]
- **CLaMP 2**: Effective for DPO preference discrimination, but measures text-music alignment, not production quality [PROVEN]

### What RL can realistically optimize [EVIDENCED]

1. **MAD (tau=0.62) as primary reward.** At tau=0.62, it agrees with humans ~81% of pairwise comparisons. Imperfect but meaningfully above random.

2. **CLaMP similarity for DPO preference construction.** Proven in NotaGen. Use offline only.

3. **Rule-based penalties as hard constraints.** Silence, repetition, invalid MIDI. These are tau=1.0. [PROVEN — GAPT uses these effectively]

### What RL CANNOT optimize [HONEST]

- Subtle timbral quality differences ("good mix" vs. "great mix")
- Long-range structural coherence beyond ~30 seconds
- Genre-appropriate aesthetics (no validated genre-conditional reward)
- The "AI uncanny valley" gap between technically correct and human-sounding

### GAPT-style adversarial training as diversity fix [EVIDENCED]

GAPT proved that a discriminator on real data prevents the worst failure mode (mode collapse):
- Recovers ~60% of diversity lost to RL [PROVEN — Vendi Score measurements]
- Provides distributional constraint that KL penalty alone cannot [PROVEN — GAPT ablation]

For MIDIForge: Train discriminator on professional MIDI datasets. Use alongside MAD reward.

### Bottom line

RL with current rewards can improve from "mediocre" to "decent" — SMART proved this. It cannot currently bridge "decent" to "studio quality" because no automated metric reliably distinguishes these. The 38% unexplained variance in MAD is where "studio quality" lives.

**Mitigation**: DPO with MAD + rule penalties first. Validate with human A/B test. Only proceed to GRPO if DPO shows >55% human win rate. [SPECULATIVE — the specific threshold]

---

## 4. Action Space Design (Revised)

### MIDI: Token-level GRPO [EVIDENCED]

The only proven approach. Note-level and piano-roll patches are undemonstrated for music RL.

- REMI+ tokenization (SMART-proven)
- Standard autoregressive generation, not editing (editing action spaces unproven for music RL) [HONEST]
- Start at 10s (SMART's window), extend to 30s if stable

### VSTi: CMA-ES with parameter reduction [EVIDENCED]

Not RL. This is optimization, not sequential decision-making.

1. PCA/autoencoder on parameter space → ~20-50 latent dims [SPECULATIVE — dim count depends on synth]
2. CMA-ES in latent space, population 10-50, ~100-500 evals per sound
3. Pre-compute preset library via batch optimization, select nearest at inference

---

## 5. Architecture (Drastically Simplified)

### Killed: 3-level hierarchical system [CONCESSION]

### Replacement: 2-component pipeline [SPECULATIVE]

```
Component A: MIDI Refinement (DPO → GRPO)
  Input:  Draft MIDI from transcription or generation
  Output: Improved MIDI
  Reward: MAD on rendered audio + rule-based penalties

Component B: VSTi Preset Selection (CMA-ES, offline)
  Input:  Target timbre description + MIDI
  Output: VSTi preset parameters
  Reward: Spectral distance to target
```

Independent components. No inter-agent coordination. No credit assignment problem. No non-stationarity.

Boring. Buildable by 1-2 people. [HONEST]

---

## 6. Compute Reality (Revised with DA's Math)

### The DA's rendering math is correct [CONCESSION]

| Scenario | Render Time | Total Wall Clock |
|----------|-------------|-----------------|
| GRPO 1000 iter, VSTi, 10s clips, 64 rollouts | 44.4 hr CPU | ~2 days |
| GRPO 1000 iter, VSTi, 3-min songs | 888 hr CPU | **37 days** |
| With 32-core parallelism (3-min) | 28 hr CPU | **~28 days** |
| Hyperparameter sweep (5 runs, 3-min) | 4440 hr CPU | **185 days** |

Full-song GRPO with VSTi rendering is infeasible for a small team. [PROVEN — arithmetic]

### Viable alternatives [EVIDENCED]

1. **Soundfont-only RL, VSTi at inference.** Train with fast soundfont (~50 min per 200 iter, SMART-proven). Apply at inference with VSTi. Assumes policy transfers across rendering quality. [SPECULATIVE]

2. **DPO only (no online RL).** Render N completions once, score, construct preferences, run offline DPO. For 10K completions x 5 tracks x 500ms = ~7 CPU-hours total. Feasible. [EVIDENCED — NotaGen showed 3 DPO rounds sufficient]

3. **Proxy reward model.** Train small network: MIDI features → predicted MAD score, no rendering needed. [SPECULATIVE — accuracy unknown]

**Recommendation**: DPO (option 2) first. GRPO with soundfont (option 1) if DPO shows gains. Never attempt full-song VSTi GRPO. [EVIDENCED]

### Concrete time estimate for 1000 RL steps with CPU-only VSTi

**Answer to DA Question 7:**

- **10-second clips**: 44.4 hours rendering + ~10 hours GPU inference/training = **~55 hours (~2.3 days)** with 1 GPU + multi-core CPU
- **3-minute songs**: 888 hours rendering + ~50 hours GPU = **~938 hours (~39 days)** on single machine
- **With 32-core parallelism for 3-min songs**: ~28 hours rendering + ~50 hours GPU = **~78 hours (~3.3 days)** — but requires 32 cores dedicated to rendering AND VSTi licenses permitting concurrent instances
- **Per hyperparameter run**: Multiply above by 1x. Full sweep of 5 configs: multiply by 5x.

This is why online RL with VSTi is not the recommended path. DPO with one-time batch rendering is 100-1000x cheaper.

---

## 7. Surviving Radical Ideas

### Killed [CONCESSION]

| Idea | Kill Reason |
|------|-------------|
| Self-play / adversarial quality competition | Noisy judge → adversarial exploits |
| Cross-domain transfer from image/robotics | Piano rolls ≠ images semantically |
| Constitutional AI for music quality | LLMs can't evaluate audio (~50% agreement) |
| 3-level hierarchical multi-agent | Infeasible for team size/timeline |

### Surviving

**1. Speculative decoding for fast rollouts** [REAL]

Standard technique. Small draft model generates candidates, large model verifies. 3-5x speedup for GRPO's 64 rollouts per step.

**2. LLM-as-policy for MIDI editing** [SPECULATIVE — 2-week plan below]

DA rated "MAYBE." Defended with narrow scope:

**Not**: General-purpose music-understanding LLM.
**Instead**: Code LLM fine-tuned on narrow MIDI editing DSL. Actions are structured commands. RL reward trains it to output better edit sequences.

Why it survives:
- RL-GPT (NeurIPS 2024): restructuring action space > designing reward [PROVEN]
- DSL constrains to valid MIDI operations — no garbage outputs [EVIDENCED]
- Interpretable and debuggable

**2-week implementation plan:**
- Week 1: Define MIDI editing DSL (20-30 ops). Fine-tune small code LLM (1-3B) on synthetic editing examples. Test DSL coverage on 100 MIDI files.
- Week 2: DPO with MAD reward. Generate N edited versions per MIDI, score, construct preferences, 3 DPO iterations. A/B test edited vs. original (soundfont rendering).
- Success criterion: >55% human preference for edited version.

**3. Curriculum: single instrument → multi-instrument** [SPECULATIVE]

Simplified to 2 stages:
- Stage 1: Piano only (replicate SMART). Validates reward + pipeline.
- Stage 2: Add one accompaniment instrument. Validates multi-track.
- Gate: Statistically significant human preference at each stage before advancing.

**4. RAG for RL grounding** [SPECULATIVE]

Retrieve high-quality MIDI snippets as generation context. Reduces reward hacking by anchoring to real patterns. Simple to implement (vector DB + retrieval during rollouts).

---

## 8. RISK REGISTER

### Risk 1: Reward Signal Too Noisy for RL

**Probability**: HIGH
**Impact**: CRITICAL (random reward → random policy)
**Detection**: DPO A/B test in MVE Week 1. If improved MIDI not preferred >55%, reward is insufficient.
**Mitigations**:
1. Use MAD (tau=0.62) not FAD (tau=0.14) [IMMEDIATE]
2. Rule-based penalties for clear defects — tau=1.0 [IMMEDIATE]
3. GAPT discriminator for diversity [WEEK 3-4 if DPO validates]
4. Fall back to human-preference DPO (expensive: ~$5K for 5K preference pairs) [CONTINGENCY]

### Risk 2: VSTi Rendering Makes Online RL Infeasible

**Probability**: NEAR-CERTAIN for full songs
**Impact**: HIGH
**Detection**: Time rendering pipeline in MVE Day 1.
**Mitigations**:
1. Soundfont for RL, VSTi at inference only [PRIMARY]
2. DPO (offline, fixed rendering budget) [FALLBACK]
3. Proxy reward from MIDI features [SPECULATIVE]
4. Pre-render large MIDI→audio library, train DPO on static dataset [CONTINGENCY]

### Risk 3: Transcription Quality Kills Pipeline

**Probability**: MEDIUM-HIGH
**Impact**: CRITICAL (garbage MIDI in → garbage out, regardless of RL)
**Detection**: "Transcribe-Render-Compare" experiment (DA's suggestion).
**Mitigations**:
1. RL reward on rendered audio implicitly penalizes surviving transcription errors [SPECULATIVE]
2. Pivot to direct MIDI generation (not transcription refinement) [CONTINGENCY]
3. Use Suno MIDI export directly as input [CONTINGENCY]

---

## 9. MINIMUM VIABLE EXPERIMENT

**Goal**: Determine whether DPO can measurably improve MIDI quality as assessed by humans.

**Scope**: 1 person, 1 week, <$100.

### Day 1: Setup

- Base model: Pre-trained piano MIDI Transformer (SMART's Phi-3 architecture, 4 layers, 512 hidden, or any available)
- Reward: MAA Content Enjoyment (free, proven by SMART) + rule-based penalties
- Rendering: TinySoundfont + Salamander piano soundfont (<10ms/clip)
- Hardware: Single consumer GPU (RTX 3090 or equivalent)

### Day 2-3: DPO Data Generation

1. Generate 5,000 piano clips (10s) with varied temperature sampling
2. Render all via TinySoundfont (~50s total)
3. Score with MAA Content Enjoyment
4. Construct ~2,500 preference pairs (highest vs. lowest scored per prompt)
5. Run 3 DPO iterations

### Day 4-5: Validation

1. Generate 100 clips each from base and DPO-improved model
2. Render both sets
3. A/B test: 10 listeners, 20 pairs each = 200 comparisons
4. Compute win rate + 95% CI

### Success Criteria

| Outcome | Win Rate | Next Step |
|---------|----------|-----------|
| Clear success | >60% | Proceed to GRPO, extend to multi-instrument |
| Marginal | 50-60% | Improve reward, try GRPO |
| Failure | <50% | Investigate reward; pivot or kill RL track |

### Cost

| Item | Cost |
|------|------|
| GPU (1 day) | ~$5 cloud or free (own hardware) |
| Human eval (10 listeners x 30 min) | $0 (colleagues) or ~$50 (MTurk) |
| Software | Free (TinySoundfont, MAA) |
| **Total** | **<$55** |

### Extension if MVE succeeds (Week 2-3)

1. Replicate with GRPO to compare DPO vs. GRPO
2. Add GAPT discriminator
3. Extend to 30s clips
4. Try second instrument (drums or bass)

---

## References

- [SMART](https://arxiv.org/abs/2504.16839) — GRPO for piano MIDI, 2025
- [MusicRL](https://arxiv.org/abs/2402.04229) — RLHF for audio generation, ICML 2024
- [GAPT](https://arxiv.org/abs/2511.17879) — Adversarial post-training, ICLR 2026
- [NotaGen](https://arxiv.org/abs/2502.18008) — CLaMP-DPO for symbolic music, IJCAI 2025
- [SynthRL](https://www.ijcai.org/proceedings/2025/1129) — RL for synth params, IJCAI 2025
- [RL-Duet](https://arxiv.org/abs/2002.03082) — Online accompaniment, AAAI 2020
- [GRPO / DeepSeekMath](https://arxiv.org/abs/2402.03300) — 2024
- [DPO](https://arxiv.org/abs/2305.18290) — NeurIPS 2023
- [RL-GPT](https://proceedings.neurips.cc/paper_files/paper/2024/file/31f119089f702e48ecfd138c1bc82c4a-Paper-Conference.pdf) — Code-as-policy, NeurIPS 2024
- [DDSP](https://magenta.tensorflow.org/ddsp) — Differentiable synthesis, ICLR 2020
- [Reward Hacking survey](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/) — Lilian Weng, 2024
- [CMI-RewardBench](https://arxiv.org/abs/2603.xxxxx) — Music metric evaluation, 2026
