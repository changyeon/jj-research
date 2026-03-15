# MIDIForge Devil's Advocate Report v2 — Scorecard

**Date:** 2026-03-16

---

## 1. SCORECARD

### Agent 1: Transcription Scout

| Round 1 Critique | Status |
|---|---|
| "80-90% F1 is pulled from thin air" | **ADDRESSED.** Retracted the number entirely. Now says "I refuse to give a number without measurement." Honest. |
| "Circular reasoning on Suno MIDI quality" | **ADDRESSED.** Added explicit go/no-go gate: Suno MIDI F1 > 70% or kill Idea A. |
| "No evaluation on Suno/Udio audio" | **ADDRESSED.** MVE protocol designed (1 week, $30-130). This is exactly what I asked for. |
| "12 engineering tasks in 6 months" | **ADDRESSED.** Cut to 6 core tasks. Re-synthesis loop, CC estimation, text conditioning moved to stretch goals. |
| "Separation benefit on AI audio unproven" | **PARTIALLY ADDRESSED.** Cited a separation→transcription pipeline paper but still no AI-audio-specific evidence. Acknowledged as needing empirical validation. |
| Hidden dependency on Suno MIDI export | **ADDRESSED.** Listed as Risk 2 with explicit detection and mitigation. |

### Agent 2: RL Strategy

| Round 1 Critique | Status |
|---|---|
| "Stitches together never-combined approaches" | **ADDRESSED.** Added honest gap table showing 3 of 6 dimensions are CRITICAL. No longer pretends it's straightforward. |
| "Constitutional AI for music is fantasy" | **ADDRESSED.** Killed. |
| "Self-play converges to adversarial examples" | **ADDRESSED.** Killed. |
| "Cross-domain transfer from image/robotics" | **ADDRESSED.** Killed. |
| "3-level hierarchical multi-agent is fantasy" | **ADDRESSED.** Killed. Replaced with flat 2-component pipeline. |
| "Compute estimate is laughably optimistic" | **ADDRESSED.** Accepted my math. Revised to show full-song VSTi GRPO is infeasible. Recommends DPO instead. |
| "If FAD tau=0.14, what does RL optimize?" | **ADDRESSED.** Explicitly says "FAD near-useless as RL reward." Proposes MAD (tau=0.62) with kill criterion: tau < 0.3 → abandon RL. |

### Agent 3: VSTi Engineering

| Round 1 Critique | Status |
|---|---|
| "SynthAX is a toy synthesizer" | **PARTIALLY ADDRESSED.** Reframed as "gradient proxy only, not production synth." Still slightly oversells the proxy value. |
| "Diff-synth-to-real transfer acknowledged as likely to fail" | **ADDRESSED.** Dropped as primary approach. Replaced with preset retrieval + CMA-ES. |
| "No DawDreamer benchmarking" | **ADDRESSED.** Admits no benchmarks exist. MVE Day 1 task is to benchmark rendering speed. |
| "Neural VSTi Emulator costs 139 hrs per synth" | **ADDRESSED.** Deferred to Phase 2. Not needed for MVP. |
| "Free VSTi can't do orchestral/acoustic/vocal" | **ADDRESSED.** Scopes v1 to electronic genres. Proposes hybrid (preserve Suno vocals via Demucs, re-render only synth elements). |
| "GPLv3 eliminates commercial deployment" | **PARTIALLY ADDRESSED.** Notes research is fine, commercial needs workaround. Fair. |

### Agent 4: Codec-Based Audio Token Editing

| Round 1 Critique | Status |
|---|---|
| "Selective replacement extrapolation beyond 750ms" | **ADDRESSED.** Retracted "replace a measure" and "instrument-specific editing." Cited longer inpainting (1.5s GACELA, MusicGen PEFT). |
| "Circular reasoning — Section 7 destroys Section 5/8" | **ADDRESSED.** Resolved contradiction: codec is now "supplementary technique" for 3 specific tasks, not primary approach. |
| "DualCodec is speech-only" | **ADDRESSED.** Conceded. SemantiCodec is the only music option. |
| "MIDI-VALLE is piano-only" | **ADDRESSED.** Conceded. Multi-instrument is speculative. |
| "Training music-specific WavTokenizer consumes entire budget" | **PARTIALLY ADDRESSED.** Proposes fine-tuning (not from scratch) and off-the-shelf SemantiCodec. Reasonable but the bridge model between two codecs is novel and risky. |
| "Kill unless music-specific codec demonstrated" | **ADDRESSED.** Demoted to "focused experiment with kill criterion." MVE tests encode-decode quality directly. |

### Agent 5: Eval Architect

| Round 1 Critique | Status |
|---|---|
| "MAA-PQ at weight 0.25 despite 10s window" | **ADDRESSED.** Demoted to Tier 2. SongEval promoted to primary. |
| "Combining weak signals doesn't fix weakness" | **PARTIALLY ADDRESSED.** Introduces hard gates (binary veto) separate from soft rewards. Good architectural fix. But the soft rewards still have unknown correlation on AI-generated music. |
| "SongEval > MAA lacks specific numbers" | **ADDRESSED.** Marked [EVIDENCED] not [PROVEN]. Honest. |
| "Quality Diff Model lacks paired dataset" | **ADDRESSED.** Now cites Cambridge Multitracks, MedleyDB, ENST-Drums. |
| "7-component reward is unstable" | **ADDRESSED.** Reduced to 4 soft signals + 2 hard gates. Recommends starting with single reward and adding incrementally. |
| "8 models to build is a full project" | **ADDRESSED.** MVE uses zero custom training — all off-the-shelf. |
| "5k expert pairs at $50-100/hr is expensive" | **ADDRESSED.** Revised to 2k pairs at $7.50/pair via Prolific = $15k. Expensive but budgeted. |

### Agent 6: Wildcard Thinker

| Round 1 Critique | Status |
|---|---|
| "Score-guided enhancement assumes accurate MIDI" | **ADDRESSED.** Demoted from core idea to optional add-on. Enhancement must work without MIDI. |
| "SonicMaster already handles enhancement" | **ADDRESSED.** Reframed: fork SonicMaster, add AI-artifact-specific training. MIDIForge IS SonicMaster+. |
| "Groove injection is unsubstantiated" | **ADDRESSED.** Deprioritized. Acknowledged as harder than claimed. |
| "AudioLCM is generation not enhancement" | **PARTIALLY ADDRESSED.** Cites FlashSR (enhancement, single-step) as counter-evidence. Fair point but FlashSR is super-resolution, not general enhancement. |
| "ControlNet for Audio doesn't exist" | **ADDRESSED.** Killed. |
| "AlphaFold-style recycling" | **ADDRESSED.** Killed. |
| "Multi-agent debate" | **ADDRESSED.** Killed. |

---

## 2. REMAINING WEAKNESSES

### Agent 1: Transcription

1. **The MVE "PROCEED" threshold is too generous.** VSTi preferred over Suno at >25% = "proceed cautiously." That means the VSTi version LOSES 75% of comparisons and you still continue. A product that's worse 3 out of 4 times is not viable. Threshold should be >40% minimum for "proceed cautiously."

2. **Hybrid approach (preserve Suno vocals, re-render synths) adds pipeline complexity.** Now you need Demucs separation to be perfect for the stems you keep, AND transcription to be good for the stems you re-render. Two things that can go wrong instead of one.

3. **The "honest range" of 55-75% F1 is still speculative.** The lower bound (55%) is from Kwon et al. on Slakh (clean synthetic), not AI audio. AI audio could easily be below 50%.

### Agent 2: RL Strategy

1. **"Soundfont for RL, VSTi at inference" assumes policy transfers across rendering quality.** This is flagged as [SPECULATIVE] but is actually the linchpin of the entire RL strategy. If a policy optimized for TinySoundfont rendering doesn't generalize to Surge XT rendering, all RL training is wasted.

2. **DPO as the primary path is sensible but has low ceiling.** NotaGen showed 3 DPO rounds are sufficient — but for musicality in ABC notation, not for production quality in audio. The gap between "slightly better MIDI" and "studio-quality audio" may be too large for DPO to bridge.

3. **No concrete plan for multi-instrument RL.** The curriculum "Stage 2: Add one accompaniment instrument" is vague. What's the action space when editing multi-track MIDI? How do you handle inter-track coherence? This is where the real difficulty lies.

### Agent 3: VSTi Engineering

1. **Preset retrieval via CLAP assumes CLAP embeddings capture timbral similarity well enough for instrument matching.** CLAP was trained on audio-text alignment, not timbral similarity. Two presets with identical text descriptions can sound very different. Needs validation.

2. **The rendering speed benchmarks are all [SPECULATIVE].** The entire compute feasibility analysis depends on Dexed rendering at "~200x RT" and Surge XT at "~50x RT." If Surge XT renders at 5x RT (not uncommon for complex patches with effects), the 10-second-clip RL becomes 10x slower than estimated.

3. **Instrument assignment (GM program number → VSTi preset) is handwaved.** "Use General MIDI program numbers to select VSTi" — this mapping is notoriously bad. GM program 49 = "String Ensemble 1" means completely different things on different synths. A wrong instrument assignment is worse than no assignment.

### Agent 4: Codec

1. **The MVE's Condition C is "architecturally non-trivial" by the report's own admission.** SemantiCodec and WavTokenizer have different token spaces. The "simplest implementable version" (decode via SemantiCodec, re-encode via WavTokenizer) is just passing audio through two lossy codecs. This tests codec degradation, not quality improvement.

2. **The bridge model (SemantiCodec semantic → WavTokenizer acoustic) is the entire research contribution, and it has zero precedent.** Cross-codec translation between fundamentally different architectures is novel but completely unvalidated. The "linear projection" starting point is likely insufficient.

3. **Budget of $480 for MVE seems low for a 30-listener MUSHRA test on Prolific.** At $15/listener for a ~45 minute test, $450 is tight. Participants familiar with MUSHRA protocol and music evaluation command higher rates.

### Agent 5: Eval

1. **SongEval models are trained on full-length songs but RL rollouts are 10-30 seconds.** The report flags this as [SPECULATIVE] but doesn't propose a fallback. If SongEval's coherence dimension is meaningless on 10s clips, the primary reward source is compromised.

2. **The kill criterion (tau < 0.3 → abandon RL) still allows a LOT of noise.** tau=0.3 means the metric agrees with humans only ~65% of pairwise comparisons. That's 35% random noise in your reward signal. RL can technically learn from this but convergence will be very slow and unstable.

3. **Human-CLAP measures text-alignment, not production quality.** It's weighted at 0.30 in the reward stack. But for MIDIForge's goal (studio quality), text adherence is secondary to sonic quality. The weights may need rebalancing toward production metrics.

### Agent 6: Wildcard

1. **The entire strategy reduces to "fork SonicMaster + better training data."** This is sensible and achievable, but it's incremental improvement on an existing system, not a research contribution. Is that enough for the project's goals?

2. **AI-artifact degradation functions depend on AI artifacts being consistent and characterizable.** Suno v5 artifacts may differ from v4, and v6 may have entirely new artifacts. The degradation functions may need constant updating, creating a maintenance burden.

3. **The "Suno won't do mastering" argument is weak.** Suno already has "Remove FX" and editing tools. The distance from "editing tools" to "automatic mastering" is small. LANDR-style mastering is a commodity.

---

## 3. STRONGEST SURVIVING IDEAS

These ideas **gained strength** through the revision process — they withstood attack and came back with concrete plans, kill criteria, and honest evidence levels:

### 1. The "Transcribe-Render-Compare" MVE (Agent 1, Section 10)
**Why it's strong:** It costs $30-130, takes 1 week, and answers the existential question. Every agent now builds their plan around this gate. The team went from "build a 48-component pipeline" to "validate the core hypothesis in Week 1." This is the single most important improvement across all reports.

### 2. AI-Artifact-Specific Degradation Functions (Agent 6, Idea #2)
**Why it's strong:** Low-hanging fruit with high payoff. Independently valuable (publishable dataset contribution). Concrete 4-week plan. Doesn't depend on any other component working. The weakest point (artifacts changing across Suno versions) is manageable with periodic re-characterization.

### 3. DPO with MAD as Reward → Graduate to GRPO (Agent 2 + Agent 5)
**Why it's strong:** DPO avoids the rendering bottleneck entirely (offline, one-time batch render). MAD (tau=0.62) is the best available metric. Kill criterion is clear (tau < 0.3 → abandon RL). NotaGen proved DPO works for music quality. The step-up to GRPO only happens after validation. This is properly staged risk management.

### 4. Preset Retrieval via CLAP Embeddings (Agent 3)
**Why it's strong:** No training required. No differentiable-to-real transfer gap. Uses existing CLAP model + existing VSTi presets. Builds a useful asset (indexed preset library) regardless of whether the full pipeline works. Simple engineering, not research.

### 5. Hybrid Rendering: Keep Suno Vocals/Acoustic, Re-render Synths (Agent 3 + Agent 1)
**Why it's strong:** Elegantly sidesteps the hardest problems (vocal transcription, acoustic instrument realism). Leverages Demucs (proven) for separation and scopes MIDIForge to genres where it can actually win. Honest about what free VSTi can and can't do.

### 6. Hard Gates in Reward Stack (Agent 5)
**Why it's strong:** The architectural split between hard gates (binary veto) and soft rewards (optimizable) is the right answer to my "combining weak signals" critique. You can't game a hard gate — if the artifact detector fires, you get -1.0 regardless. This prevents the worst failure modes while letting RL optimize the nuances.

---

## 4. CONFIDENCE ASSESSMENT

**Rating: 5/10 — Can produce meaningful results, but "meaningful" must be scoped narrowly.**

**Why not lower (3-4):**
- The team responded well to criticism. Every agent killed ideas, added kill criteria, and designed MVEs. This is a disciplined team.
- The MVE-first approach means the project will fail fast and cheap if the hypothesis is wrong.
- Several ideas are independently valuable (artifact characterization, preset library, DPO for MIDI improvement).
- SonicMaster already proves text-conditioned audio enhancement works. Extending it with AI-specific training data is incremental but real.

**Why not higher (7-8):**
- The core hypothesis (AI audio → MIDI → VSTi → better audio) is STILL untested and I assign only ~30% probability it works for the average Suno track. The MIDI bottleneck and VSTi quality ceiling are real.
- The reward signal problem is not solved. MAD at tau=0.62 is the best we have but 38% unexplained variance is a lot of noise for RL to fight through.
- "Studio quality" remains undefined. No one has operationalized the target.
- The competitive moat is fragile. Suno v6 could obsolete the project.
- The team has not yet run a single experiment. All confidence is theoretical.

**What "meaningful results" looks like at 5/10:**
- A published characterization of AI music artifacts (novel contribution)
- A fine-tuned enhancement model that measurably improves Suno output on at least electronic genres
- Benchmarked transcription F1 on AI-generated audio (novel datapoint)
- Possibly: DPO-improved MIDI quality that renders better than baseline through VSTi

**What "meaningful results" does NOT look like:**
- A full AI-audio → MIDI → VSTi → studio-quality pipeline that works across genres
- RL that closes the gap to professional studio production
- A product that competes with Suno's own improvement trajectory

---

## 5. FINAL RECOMMENDATION

### **CONDITIONAL GO**

**Conditions (must ALL be met within first 2 weeks):**

1. **Agent 1's MVE passes the "PROCEED" gate.** Zero-shot YourMT3+ on 20 Suno songs achieves note onset F1 > 50% (I'm lowering from the report's 65% threshold to be realistic — even 50% proves *something* transfers). AND VSTi rendering is preferred over Suno in >30% of A/B comparisons for at least one genre.

2. **Agent 5's MVE shows at least one per-sample metric achieves tau > 0.3 with human ratings on AI-generated music.** If all metrics are below 0.3, online RL is not viable and the project must pivot to DPO-only or non-RL enhancement.

3. **Agent 3 confirms DawDreamer renders at >5x realtime for at least one VSTi.** If rendering is slower, the RL loop is computationally infeasible even for 10-second clips.

**If all 3 conditions met:** Proceed with 3-month Phase 1 focused on:
- AI-artifact degradation functions (Agent 6) — independent workstream
- Fine-tune transcription on domain-adapted data (Agent 1) — gated on Suno MIDI quality
- DPO with MAD reward for MIDI refinement (Agent 2) — gated on reward correlation
- Preset retrieval library (Agent 3) — independent workstream

**If any condition fails:**
- Condition 1 fails: Pivot to codec-based approach (Agent 4) or pure audio enhancement (Agent 6's SonicMaster fork) — abandon MIDI path.
- Condition 2 fails: Abandon RL entirely. Focus on supervised enhancement (SonicMaster + AI-artifact data).
- Condition 3 fails: Drop RL with VSTi. Use soundfont-only RL or DPO-only (no rendering in loop).

---

## 6. THE ONE THING

**If the team can only do ONE thing:**

**Build the AI-artifact degradation dataset and fine-tune SonicMaster on it.**

Why:
- It's the only idea that is (a) independently valuable, (b) doesn't depend on any other component, (c) produces a publishable contribution, (d) creates real training data, and (e) directly addresses the core problem (AI audio quality gap).
- If it works, it validates the entire enhancement premise and creates a foundation for everything else.
- If it fails (because AI artifacts are not consistently characterizable or because enhancement doesn't transfer to real AI audio), it saves months of wasted effort on the full pipeline.
- It costs ~$1,300 (artifact characterization) + 4-6 weeks of 1 person's time.
- It doesn't require MIDI transcription to work. It doesn't require RL. It doesn't require VSTi. It's the simplest path to a real result.

Everything else — transcription, RL, VSTi rendering, codec editing — is contingent on this working. Start here.

---

*Devil's Advocate Round 2 completed 2026-03-16.*
