# Devil's Advocate Report v2 — Round 2 Scorecard

**Date:** 2026-03-16

---

## 1. SCORECARD

### Agent 1: Transcription Scout

| Round 1 Critique | Status |
|---|---|
| "+15-30 F1" fabricated precision | **ADDRESSED** — Conceded, withdrew specific range, replaced with honest "unquantified" |
| Idea A circular reasoning (Suno MIDI too noisy) | **ADDRESSED** — Added validation gate (F1 > 50% or kill), two-stage approach, $500 budget |
| "Phantom harmonics" no citation | **ADDRESSED** — Cited ISMIR 2025 Fourier analysis paper, corrected terminology |
| Performance estimates (85-90% F1) baseless | **ADDRESSED** — Conceded, replaced with honest "60-85%, must be measured" |
| Budget underestimated | **PARTIALLY ADDRESSED** — Revised compute to $3-5K but still excludes team salaries |
| Suno API dependency | **ADDRESSED** — Cache early, design for multiple sources |
| MusicFM weight availability | **ADDRESSED** — Confirmed on HuggingFace (tky823/MusicFM) |

**v2 Grade: B+ (up from B)** — The MVE design is excellent. Concessions are genuine. The reframing from "studio-quality re-render" to "editable MIDI from AI music" is the smartest move any agent made.

### Agent 2: RL Strategist

| Round 1 Critique | Status |
|---|---|
| 35% feasibility — why use RL? | **ADDRESSED** — RL removed from MVP, gated behind prerequisites |
| SMART doesn't transfer to multi-instrument | **PARTIALLY ADDRESSED** — Cited MR-FlowDPO and NotaGen as broader evidence, but neither operates on transcription refinement specifically |
| $1,140 budget absurd | **ADDRESSED** — Revised to $6-8.5K with honest line items |
| CMA-ES unvalidated for complex VSTi | **ADDRESSED** — Killed full parameter search, replaced with preset selection + 10-20 param BO |
| Hierarchical multi-agent RL = PhD thesis | **ADDRESSED** — Killed, replaced with rule-based constraints |
| RL depends on unreliable reward | **PARTIALLY ADDRESSED** — Honest admission "I do not have a solution that fully resolves this." Best-of-N gate is the right mitigation but doesn't solve the fundamental problem |

**v2 Grade: B+ (up from B-)** — The phased approach (MVP → Best-of-N → DPO → GRPO) is sound engineering. Accepting the kill list was mature. The rendering time calculation with mitigations (7 days on 16 cores) is now credible.

### Agent 3: VSTi Engineering

| Round 1 Critique | Status |
|---|---|
| Neural VSTi emulator "HIGH feasibility" | **ADDRESSED** — Downgraded to SPECULATIVE, renamed to "Synthesizer Proxy for Sound Matching" |
| DawDreamer can't support RL loop | **ADDRESSED** — Documented multiprocessing support, concrete time estimates (4.2 hrs on 64 cores) |
| BBC SO Discover headless misleading | **ADDRESSED** — Conceded, restricted recommendation to VSCO2 CE + sfizz |
| Render time estimate a guess | **PARTIALLY ADDRESSED** — New estimate (2-15 min per 5-min piece) still marked SPECULATIVE, needs benchmarking |
| 6-stage fragile pipeline | **ADDRESSED** — Reduced to 4 stages, removed external API dependency for MVP |
| Plugin updates break automation | **ADDRESSED** — Pin versions, use VST3 parameter names, SFZ stability |

**v2 Grade: B+ (up from B)** — The revised 4-component architecture (Preset Selector → DawDreamer → Pedalboard → Output) is credible for an MVP. The honest VSTi-vs-Suno quality comparison table is the most useful new addition.

### Agent 4: Codec Explorer

| Round 1 Critique | Status |
|---|---|
| Report argues against its own thesis | **ADDRESSED** — Reframed codec as "complementary final stage," not alternative to MIDI |
| Semantic/acoustic disentanglement fails for music | **PARTIALLY ADDRESSED** — Narrowed to "same instrument, better quality" use case. Cited DeCodec. But still SPECULATIVE for music |
| Audio Photoshop scaling unvalidated | **PARTIALLY ADDRESSED** — Cited SimDPS (2s gaps), but 2s → multi-bar is still extrapolation |
| Codec-to-codec translation — kill | **ADDRESSED** — Killed |
| Codec latent arithmetic — kill | **ADDRESSED** — Killed |
| Codec RL state space — kill | **PARTIALLY ADDRESSED** — General form killed, constrained variant kept as "research direction" |

**v2 Grade: B (up from B-)** — The reframing as complementary is honest. The MVE with concrete kill signals (VISQOL thresholds) is well-designed. MIDI-VALLE as the strongest direction is a good call. But most proposals remain SPECULATIVE for music.

### Agent 5: Eval Architect

| Round 1 Critique | Status |
|---|---|
| R_total formula creates false confidence | **ADDRESSED** — Killed the 6-component formula. Replaced with 3-tier architecture (gates → scorer → human calibration) |
| KL + clipping despite citing Catastrophic Goodhart | **ADDRESSED** — Conceded incoherence. Revised: Best-of-N instead of RL for quality; RL only for well-defined sub-objectives |
| Bootstrapping circularity unresolved | **ADDRESSED** — Honest: "reward models don't replace human eval, they reduce its frequency." Periodic recalibration |
| Alpha < 0.667 unreliable | **PARTIALLY ADDRESSED** — Argued majority vote stability, CMI-RM trained successfully on this data. Valid point but the ceiling remains real |
| 5K expert comparisons at $25-50K | **ADDRESSED** — MVE uses 50 clips first, active learning reduces labeling 3-5x |

**v2 Grade: A- (up from B)** — The strongest revision. Killing the R_total formula and replacing with tiered evaluation was the right call. The honest admission that "RL on quality is premature" is intellectually courageous. The MVE with Spearman rho thresholds and decision tree is exemplary.

### Agent 6: Wildcard Thinker

| Round 1 Critique | Status |
|---|---|
| Spectrogram image restoration self-contradicted | **ADDRESSED** — Killed |
| VSTi pair circularity (free→free teaches mediocrity) | **PARTIALLY ADDRESSED** — Listed high-quality free VSTi (LABS, Vital, Piano One) but the "quality transform generalizes" claim is still SPECULATIVE |
| AlphaFold recycling — no audio validation | **ADDRESSED** — Killed, replaced with proven SDEdit approach |
| SonicMaster not peer-reviewed | **ADDRESSED** — Cited AUDIT (NeurIPS 2023) and Audio Prompt Adapter (ISMIR 2024) as peer-reviewed alternatives |
| 10 ideas competing for resources | **ADDRESSED** — Reduced to 4 surviving ideas with concrete plans |
| AudioSR only does bandwidth extension | **PARTIALLY ADDRESSED** — Acknowledged but proposes fine-tuning AudioSR for quality transforms, which is unvalidated |

**v2 Grade: B+ (up from B-)** — Much tighter focus. The VSTi pair MVE is the most actionable 1-week experiment across all agents. The honest "uncomfortable truth" about Suno v6 shows maturity.

---

## 2. REMAINING WEAKNESSES

### Agent 1 (Top 3)
1. **The <10% F1 defense is misleading.** Agent 1 says the <10% number "reflects what happens without separation, which our system never does." But Suno's audio doesn't have real stems — it's a single generated signal. BS-RoFormer separating AI audio is unvalidated territory. The 74.84 F1 on Slakh (synthetic, perfectly separable) may not transfer.
2. **The "editable MIDI" reframe dodges the quality question.** If the value prop is editability, not quality, why is MIDIForge pursuing RL optimization and VSTi rendering? The team needs to commit to one framing.
3. **The MVE doesn't test the hardest genre.** 5 pop/rock songs out of 20 isn't enough given that pop/rock is where transcription fails hardest AND where most Suno output lives.

### Agent 2 (Top 3)
1. **"50% feasibility, revised up from 35%"** for the full pipeline — still coin-flip odds. The upward revision was based on MR-FlowDPO, which works on music *generation*, not *transcription refinement*. The transfer assumption remains unvalidated.
2. **Best-of-N gate is good but doesn't test what matters.** The MVE tests whether RL improves *piano MIDI from MetaMIDI* — not whether it improves *transcribed-and-re-rendered Suno audio*. The relevant experiment is further downstream.
3. **Human evaluation costs scale badly.** "Periodic human eval every 50 steps" at $2,500-5,000 per evaluation. 10 experiments × 3 rounds = $75-150K in human eval alone. Not budgeted.

### Agent 3 (Top 3)
1. **The quality comparison table is honest but devastating.** Suno "likely wins" in 4/6 categories (piano, orchestral, guitar, full mix cohesion). Free VSTi only compete on electronic/synth and tie on drums. VSTi re-rendering is a downgrade for most music.
2. **"Users can bring their own commercial VSTi"** shifts complexity to users. Most Suno users are hobbyists, not producers with Kontakt libraries.
3. **Cloud rendering parallelism** requires DevOps infrastructure no one has budgeted time for.

### Agent 4 (Top 3)
1. **Everything remains SPECULATIVE for music.** Disentanglement evidence is all speech. Per-instrument disentanglement within music is unvalidated.
2. **Layer replacement MVE may be trivially broken.** Replacing codebooks 3-4 from a *different recording* likely produces incoherent audio — upper layers are coupled with the lower layers of their *own* recording.
3. **MIDI-VALLE is proven for piano only.** Extrapolating to multi-instrument ensemble is a major leap with zero evidence.

### Agent 5 (Top 3)
1. **MAA PQ at r~0.6-0.7 on synthetic music** explains only 36-49% of quality variance. Weak for reliable Best-of-N selection.
2. **Window aggregation formula** "mean(PQ) - lambda * std(PQ)" is SPECULATIVE. A quiet passage shouldn't penalize quality.
3. **$5/song human fallback** doesn't scale for training (1000 songs/day = $5,000/day).

### Agent 6 (Top 3)
1. **"Quality transform generalizes"** is the critical unvalidated assumption. A model trained on FluidSynth→Vital may learn "add Vital's harmonics" rather than "add professional-sounding harmonics."
2. **AudioSR fine-tuning for quality transforms is untested.** The architecture is optimized for bandwidth extension, not cross-domain quality transfer.
3. **Suno v6 risk at 60% probability** means >50% chance the primary value proposition shrinks before shipping.

---

## 3. STRONGEST SURVIVING IDEAS

Ideas that **gained strength** through revision:

1. **Best-of-N Reranking with MAA PQ (Agent 5)** — Every agent converged on "selection, not optimization." CMI-RewardBench proves monotonic improvement N=1→10. This should be the quality strategy for months 1-3.

2. **MVE-First Development (All Agents)** — Every agent now has a 1-2 week, <$500 experiment with concrete kill signals. Excellent engineering discipline.

3. **VSTi Pair Training Data (Agent 6)** — Survived circularity critique. 1-week MVE with AudioSR fine-tuning is the fastest path to a tangible result. The dataset has independent value.

4. **Tiered Evaluation: Gates → Scorer → Human (Agent 5)** — Dramatically simpler and more honest than v1's R_total formula.

5. **"Editable MIDI" Value Proposition (Agent 1)** — Survives Suno v6 risk. Doesn't require VSTi to sound better than AI generation. Different product, different market.

6. **MIDI-VALLE Hybrid Path (Agent 4)** — MIDI structure + codec timbre. Proven for piano. Eliminates VSTi bottleneck. Best long-term architecture if it scales.

---

## 4. CONFIDENCE ASSESSMENT

**Score: 5/10 — Conditional viability.**

**Why not higher:**
- The core hypothesis (MIDI→VSTi re-rendering improves over Suno) is untested. Agent 3's table shows Suno likely wins 4/6 genres.
- Transcription quality on AI-generated pop/rock is unmeasured — the most critical number doesn't exist.
- Suno v6 risk at 60% (Agent 6) means >50% chance the value prop shrinks mid-project.
- Inter-annotator agreement alpha 0.38-0.45 puts a low ceiling on reward model quality.

**Why not lower:**
- All agents have concrete, cheap MVEs with kill signals — excellent risk management.
- "Editable MIDI" reframe creates a value prop that survives Suno improvements.
- Best-of-N reranking is proven and doesn't require solving the reward model problem.
- The tooling stack (DawDreamer, Pedalboard, Surge XT, sfizz) is proven and free.
- VSTi pair training data is a unique, copyright-clean asset with independent value.

**Breakdown:**
- 8/10 — team can build a working pipeline (transcription → MIDI → VSTi → audio)
- 6/10 — output quality is useful (not worse than input)
- 3/10 — RL meaningfully improves quality beyond Best-of-N
- 2/10 — result is "studio quality"

---

## 5. FINAL RECOMMENDATION

### CONDITIONAL GO

**Conditions (all must be met before committing beyond Month 1):**

1. **Run the Re-rendering Test in Week 1.** Best available transcription of Suno audio, rendered through best free VSTi. If no one would use the output — stop. Hard gate.

2. **Measure actual F1 of YourMT3+ on 20 Suno songs by Week 2.** If F1 < 40% on pop/rock, pivot away from transcription. Consider: Suno MIDI + cleanup, MIDI-VALLE hybrid, or pure audio enhancement.

3. **Validate MAA PQ correlation on MIDIForge outputs by Week 3.** If Spearman rho < 0.5 vs. human judgments, you have no automated quality signal. Fall back to human-only evaluation.

4. **Commit to ONE value proposition by Week 4:**
   - (a) "Editable MIDI from AI music" — survives Suno v6
   - (b) "Studio-quality re-rendering" — at risk from Suno v6
   - (c) "Controllable audio enhancement" — survives Suno v6

   These are different products. Pick one.

**If conditions 1-4 pass:** GO with 6-month timeline.
**If condition 1 or 2 fails:** Pivot to pure audio enhancement (skip MIDI entirely).
**If condition 3 fails:** Proceed but accept human-bottlenecked quality iteration.
**If condition 4 is never answered:** Project will drift and produce nothing shippable.

---

## 6. THE ONE THING

**Build Agent 6's VSTi Pair Training Data pipeline and fine-tune AudioSR on it. Test whether the quality transform generalizes to Suno audio.**

Why this over everything else:

1. **Fastest path to a tangible result.** 1 person, 1 week, <$100.
2. **Tests the core bet.** If learned quality transforms improve Suno audio, the concept is validated. If not, you've saved months.
3. **Produces a reusable asset.** The dataset has value regardless of outcome. Copyright-clean. Not Suno-dependent.
4. **Independent of the hardest unsolved problems.** No transcription accuracy needed. No reward model correlation. No RL debugging. No VSTi pipeline.
5. **Answers the most important question:** "Can we make AI-generated music sound better at all?"

Do this first. Everything else follows.

---

*The reports are dramatically better. The team now has honest self-assessments, concrete MVEs, and clear kill signals. The remaining risk is scope creep — the temptation to pursue all good ideas instead of the one that matters most.*
