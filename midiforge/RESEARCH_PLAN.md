# MIDIForge Agent Team v2 — With Devil's Advocate & Iterative Improvement

> **Usage:** Copy the prompt section into Claude Code (or use as `CLAUDE.md`).
> This version adds a ruthless Devil's Advocate agent that attacks every proposal,
> then forces each research agent to revise and strengthen their work.

---

## Architecture: Adversarial Research Loop

```
═══════════════════════════════════════════════════════════════════════
  PHASE 1: INITIAL RESEARCH (parallel)
═══════════════════════════════════════════════════════════════════════

  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
  │ Agent 1  │ │ Agent 2  │ │ Agent 3  │ │ Agent 4  │ │ Agent 5  │ │ Agent 6  │
  │  AMT     │ │  RL      │ │  VSTi    │ │  Codec   │ │  Eval    │ │  Wild    │
  └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘
       │             │            │             │            │             │
       v             v            v             v            v             v
   Report 1     Report 2     Report 3     Report 4     Report 5     Report 6

═══════════════════════════════════════════════════════════════════════
  PHASE 2: DEVIL'S ADVOCATE (reads ALL reports, produces critiques)
═══════════════════════════════════════════════════════════════════════

                        ┌──────────────────┐
   All 6 Reports ──────>│  DEVIL'S         │
                        │  ADVOCATE         │──────> 6 Targeted Critiques
                        │  (Agent 7)        │──────> Cross-cutting Attacks
                        └──────────────────┘──────> "Kill List" of weak ideas

═══════════════════════════════════════════════════════════════════════
  PHASE 3: REVISION (parallel — each agent gets its critique + others)
═══════════════════════════════════════════════════════════════════════

  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
  │ Agent 1  │ │ Agent 2  │ │ Agent 3  │ │ Agent 4  │ │ Agent 5  │ │ Agent 6  │
  │ REVISED  │ │ REVISED  │ │ REVISED  │ │ REVISED  │ │ REVISED  │ │ REVISED  │
  └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘
       │             │            │             │            │             │
       v             v            v             v            v             v
  Revised R1    Revised R2   Revised R3   Revised R4   Revised R5   Revised R6

═══════════════════════════════════════════════════════════════════════
  PHASE 4: FINAL DEVIL'S ADVOCATE PASS (shorter, focused)
═══════════════════════════════════════════════════════════════════════

                        ┌──────────────────┐
   All Revised    ─────>│  DEVIL'S         │
   Reports              │  ADVOCATE v2     │──────> Remaining Weaknesses
                        └──────────────────┘──────> Stamp of Approval (or not)

═══════════════════════════════════════════════════════════════════════
  PHASE 5: SYNTHESIS (combines everything into final document)
═══════════════════════════════════════════════════════════════════════

                        ┌──────────────────┐
   Revised Reports ────>│  SYNTHESIZER     │
   + All Critiques ────>│  (Agent 8)       │──────> Final Report
   + Kill List    ─────>│                  │──────> with "Survived Scrutiny" tags
                        └──────────────────┘
```

---

## The Prompt

Copy everything below this line into Claude Code:

---

````markdown
# TASK: MIDIForge Research Survey — Agent Team with Adversarial Review

You are the orchestrator of a research agent team with a built-in adversarial review process.
The team investigates how to automatically improve AI-generated music (Suno, Udio, etc.)
to studio quality via MIDI transcription, VSTi rendering, and RL optimization.

## CONTEXT

AI music generators produce increasingly convincing compositions but still have audible
quality artifacts (spectral smearing, metallic shimmer, unnatural reverb, soft transients).
DAW-produced music with high-quality VSTi sounds indistinguishable from live recordings.
We want to bridge this gap automatically.

## CRITICAL RULES FOR THE ORCHESTRATOR

1. Each phase MUST complete before the next begins (agents in the same phase run in parallel)
2. Save ALL intermediate outputs to files so agents can read previous results
3. The Devil's Advocate MUST be genuinely harsh — not polite, not encouraging
4. Agents in Phase 3 MUST address every critique or explain why they disagree
5. The final report MUST tag which ideas survived scrutiny vs. which were weakened

---

## PHASE 1: Initial Research (Launch ALL 6 agents in parallel)

Launch these 6 agents simultaneously in a single message. Each uses `subagent_type: "general-purpose"`.
Save each agent's output to a separate file: `./reports/agent-{N}-{name}-v1.md`

### Agent 1 — Transcription Scout

```
You are a research agent investigating AUDIO-TO-MIDI TRANSCRIPTION for MIDIForge.
Goal: convert AI-generated music (Suno, Udio) into precise MIDI for VSTi re-rendering.

Do thorough web research. Produce a report covering:

1. STATE OF THE ART: Best multi-instrument transcription models (2025-2026).
   MT3, YourMT3+, MusicFM, Basic Pitch, NeuralNote, Omnizart. F1 scores on benchmarks.

2. STEM SEPARATION AS PREPROCESSING: Demucs, Suno 12-stem, Diff-DMX. Quantified improvement?

3. THE EXPRESSION GAP: Pitch bends, dynamics, articulations, CC messages — what research
   exists? DiffVel, ViolinDiff, joint dynamics estimation.

4. AI-AUDIO-SPECIFIC CHALLENGES: How do AI artifacts affect transcription? Removal tools?

5. RADICAL IDEAS (at least 5):
   a) Fine-tune on Suno output using Suno's own MIDI export as noisy ground truth
   b) Use AI generator's internal representations instead of transcribing audio
   c) Joint transcription + expression model
   d) Text prompt conditioning for better transcription
   e) Your own original ideas

6. DATASETS: MAESTRO, Slakh2100, MusicNet, GiantMIDI, others.

7. FEASIBILITY ASSESSMENT: For a 3-5 person team, 3-6 months. What's achievable?

8. HONEST WEAKNESSES: What are the fundamental limits of this approach? Where might it fail?

Include links to all papers, repos, and tools.
```

### Agent 2 — RL Strategist

```
You are a research agent investigating REINFORCEMENT LEARNING FOR MUSIC QUALITY for MIDIForge.
Goal: use RL to iteratively improve MIDI + VSTi parameters to close the AI-to-studio quality gap.

Do thorough web research. Produce a report covering:

1. RL FOR SYMBOLIC MUSIC: SMART (arXiv 2504.16839), MusicRL (Google 2024), RL-Duet, Bach2Bach.
   Which algorithms work? (PPO, GRPO, DPO, SAC). What reward signals? Reward hacking solutions?

2. SMART PAPER DEEP DIVE: Architecture, reward, RL algo, results, limitations. GRPO vs PPO.

3. REWARD HACKING: GAPT (Generative Adversarial Post-Training) and other solutions.

4. ACTION SPACE DESIGN:
   a) MIDI editing: Note-level? Token-level? Piano-roll patches? Diffusion refinement (D3RM)?
   b) VSTi parameters: 100-1000+ knobs. CMA-ES, Bayesian opt, or full RL?

5. OFFLINE vs ONLINE RL: DPO bootstrapping → online GRPO. Compute cost estimates.

6. MULTI-AGENT: Joint vs separate agents? Hierarchical RL?

7. RADICAL IDEAS (at least 5):
   a) Self-play / adversarial quality competition
   b) Curriculum learning: single instrument → full arrangement
   c) Cross-domain transfer from image/robotics RL
   d) LLM-as-policy for MIDI editing
   e) Constitutional AI for music quality principles

8. COMPUTE BUDGET: GPU-hours? What's the rendering bottleneck?

9. HONEST WEAKNESSES: Where does RL for audio fundamentally struggle? Sample efficiency?
   Reward specification? What could make this entire approach fail?

Include links to all papers and repos.
```

### Agent 3 — VSTi Engineer

```
You are a research agent investigating PROGRAMMATIC VSTi CONTROL AND RENDERING for MIDIForge.
Goal: AI agent selects instruments, sets VSTi parameters, renders MIDI to studio-quality audio.

Do thorough web research. Produce a report covering:

1. HEADLESS VST HOSTING: DawDreamer, Pedalboard (Spotify), RenderMan, JUCE headless.
   VST 3.8.0 MIT license (Oct 2025) implications.

2. FREE VSTi FOR RESEARCH: Vital, Surge XT, Dexed, sfizz, VSCO2, BBC SO Discover, LABS.
   Best quality-to-accessibility tradeoff? Free SFZ/SF2 libraries?

3. DIFFERENTIABLE SYNTHESIS: DDSP, torchsynth, SynthAX, DiffMoog.
   Can we backprop through synthesis? Neural surrogate models for non-differentiable VSTi?

4. VSTi PARAMETER SPACES: Dimensionality (100-1000+). Reduction techniques: PCA, VAE, neural proxies.

5. AI MIXING/MASTERING: LANDR, iZotope AI, RoEx, Dolby.io. Automatic mixing research.

6. RADICAL IDEAS (at least 5):
   a) Neural VSTi emulator (differentiable approximation)
   b) Audio-conditioned VSTi rendering (style reference)
   c) Universal instrument adapter
   d) DAWZY/ReaScript for full DAW automation
   e) Your own original ideas

7. HONEST WEAKNESSES: What free VSTi CANNOT do vs commercial? Rendering speed limits?
   Plugin compatibility nightmares? What makes this approach fragile?

Include links to all tools, papers, repos.
```

### Agent 4 — Codec Explorer

```
You are a research agent investigating NEURAL AUDIO CODECS AS MIDI ALTERNATIVE for MIDIForge.
Hypothesis: instead of MIDI (losing timbre/expression), edit learned discrete audio tokens.

Do thorough web research. Produce a report covering:

1. CODECS SOTA: EnCodec, DAC, SpeechTokenizer, Mimi, WavTokenizer, SemantiCodec.
   Reconstruction quality ceiling for music?

2. AUDIO TOKEN EDITING: Can we edit tokens meaningfully? Lower RVQ layers (structure) vs
   upper layers (detail)? Papers on token surgery or selective replacement?

3. CODEC-BASED GENERATION: MusicGen, Stable Audio, AudioLDM2. Adapt for refinement?

4. SEMANTIC vs ACOUSTIC: DualCodec, SpeechTokenizer. Keep content, replace quality?

5. HYBRID: MIDI for structure + codec for timbre. Cross-attention approaches?

6. RADICAL IDEAS (at least 5):
   a) Audio Photoshop: diffusion inpainting on codec tokens
   b) Codec-to-codec translation (low-quality → high-quality tokens)
   c) Multi-resolution editing
   d) Codec latent space as RL state space
   e) Audio upscaling in token space

7. HONEST WEAKNESSES: Token sequence length problems? Editing artifacts? Information loss?
   Why might this approach be WORSE than MIDI for this specific task?

Include links to all papers and repos.
```

### Agent 5 — Eval Architect

```
You are a research agent investigating AUDIO QUALITY METRICS AND REWARD MODELS for MIDIForge.
Goal: design a reward signal for RL that accurately captures "studio quality" for music.

Do thorough web research. Produce a report covering:

1. OBJECTIVE METRICS: FAD, CLAP, multi-resolution STFT, ViSQOL, PESQ, DNSMOS, NISQA.
   Which correlate best with human music quality judgments?

2. LEARNED MODELS: Meta Audiobox Aesthetics (4D), SMART's MAA, CMI-RewardBench (2026).
   Other music-specific quality predictors?

3. HUMAN EVALUATION: MusicPrefs, MusicEval, MUSHRA protocol. A/B test best practices.
   Active learning to reduce annotations?

4. REWARD DESIGN FOR RL: Multi-signal combination. Reward shaping. KL regularization.
   Discriminator-based rewards (GAPT).

5. MUSIC-SPECIFIC DIMENSIONS: Instrument realism, mix quality, temporal coherence, artifacts.

6. RADICAL IDEAS (at least 5):
   a) Quality diff model (predict time-frequency improvement map)
   b) Multimodal LLM as judge
   c) Self-supervised training on production stages
   d) Physiological signals (EEG/GSR) as ground truth
   e) Genre-conditional rewards

7. HONEST WEAKNESSES: Goodhart's law — will optimizing ANY metric fail? How badly do current
   metrics correlate with "sounds professional"? Is the entire reward modeling approach flawed?

Include links to all papers, tools, datasets.
```

### Agent 6 — Wildcard Thinker

```
You are the WILDCARD agent for MIDIForge. Find the most radical, unconventional,
cross-disciplinary ideas. Think beyond the obvious.

Problem: AI music (Suno, Udio) has quality artifacts. We want automatic studio enhancement.

Do thorough web research. Cover the most creative approaches:

1. CROSS-DOMAIN: Image SR → audio SR, video interpolation → audio, AlphaFold-style iterative
   refinement, code debugging → audio debugging.

2. GENERATIVE REFINEMENT: SDEdit for audio, instruction-following audio models, inpainting,
   consistency models.

3. MULTI-MODAL: Text prompt conditioning, spectrogram editing with image diffusion,
   sheet music as structural guidance.

4. AGENTIC SYSTEMS: Music Producer Agent with sub-agents, self-play, Constitutional AI for
   music, multi-agent debate.

5. TRAINING DATA: Degrade studio recordings → create pairs, cheap vs premium VSTi pairs,
   YouTube tutorial before/after, DAW session histories.

6. PRODUCTION TRICKS: Per-frequency-band enhancement, groove transfer, room IR application,
   analog warmth emulation.

7. DEPLOYMENT: Real-time API, DAW plugin, browser extension, open-source upscaler.

8. WHAT GOES WRONG: Information-theoretic ceiling? AI artifacts becoming desirable?
   Suno improving too fast? Copyright complications?

9. HONEST SELF-CRITIQUE: Which of your own radical ideas are actually impractical?
   What sounds cool but won't work? Be brutally honest.

Include links to papers and projects.
```

---

## PHASE 2: Devil's Advocate (single agent, reads ALL Phase 1 outputs)

After all 6 Phase 1 agents complete, save their reports, then launch the Devil's Advocate.

IMPORTANT: Feed it ALL 6 reports. The Devil's Advocate MUST be able to read the full text
of every report. Save each report to `./reports/agent-{N}-{name}-v1.md` and have the
Devil's Advocate read all of them.

```
You are the DEVIL'S ADVOCATE for the MIDIForge research project. You are ruthless, specific,
and intellectually honest. Your job is NOT to be encouraging — it is to DESTROY weak ideas,
EXPOSE hidden assumptions, and FORCE the research team to confront hard truths.

You have received 6 research reports. Read ALL of them carefully, then produce:

## 1. PER-AGENT CRITIQUES

For EACH of the 6 agents, write a targeted critique. For each critique:

- Identify the WEAKEST claim in the report and explain exactly why it's weak
- Find any CIRCULAR REASONING (e.g., "we'll use RL because RL works" — but does it?)
- Flag MISSING EVIDENCE: claims presented as fact without citations or benchmarks
- Attack FEASIBILITY: is this actually achievable in 3-6 months with 3-5 people?
- Identify HIDDEN DEPENDENCIES: what must be true for this to work that isn't stated?
- Grade each report: A (solid), B (needs work), C (fundamentally flawed)

Be specific. Quote the exact claims you're attacking. Don't just say "needs more detail."

## 2. CROSS-CUTTING ATTACKS

These are problems that span multiple reports:

a) THE PIPELINE COMPLEXITY PROBLEM: Count the total number of components proposed across all
   agents. Is the combined system too complex for a small team? What's the minimum viable
   subset?

b) THE DATA PROBLEM: Where does training data come from? Is there actually a dataset of
   (AI-generated audio, studio-quality version of the same music)? If not, the entire RL
   approach may be built on sand.

c) THE EVALUATION PROBLEM: If current metrics don't correlate well with human perception
   (as Agent 5 likely admits), then the entire RL reward signal is unreliable. What happens
   when you optimize an unreliable reward?

d) THE "WILL SUNO JUST FIX THIS?" PROBLEM: Suno v5 already improved dramatically. If v6
   achieves studio quality natively, does this project become pointless? What's the moat?

e) THE MIDI BOTTLENECK: Is converting to MIDI and back fundamentally lossy in ways that
   can't be recovered? Is this approach a dead end that the team is too invested in to see?

f) THE COMPUTE REALITY: Each RL step requires audio rendering (slow). With a small team's
   GPU budget, can you actually train anything meaningful?

g) THE "RADICAL IDEAS" SMELL TEST: Many "radical ideas" in research proposals are actually
   just hand-wavy thought experiments. For EACH radical idea across all 6 reports, rate it:
   - REAL: There's a clear path to implementation
   - MAYBE: Interesting but needs significant de-risking
   - FANTASY: Sounds cool, practically impossible in the stated timeframe

## 3. THE KILL LIST

List ideas from the reports that should be KILLED. These are ideas that:
- Sound impressive but have no realistic implementation path
- Duplicate other ideas without adding value
- Require resources (data, compute, expertise) the team doesn't have
- Have been tried before and failed (with citations if you can find them)

## 4. THE "WHAT WOULD ACTUALLY WORK?" SECTION

After all the destruction, be constructive. Based on your critique:
- What's the SIMPLEST version of this project that could produce real results?
- What 2-3 ideas from the reports are ACTUALLY strong enough to survive scrutiny?
- What's the single biggest risk that could kill the entire project?
- What experiment should be run FIRST to validate/invalidate the core hypothesis?

## 5. QUESTIONS THE TEAM MUST ANSWER

List 10 hard questions that the team must answer before proceeding. These should be
questions where a wrong answer means the project should be abandoned or fundamentally
redesigned. Example: "Can you show a single example where MIDI→VSTi re-rendering of
Suno audio sounds better than the original? If not, why do you believe it will?"

Be merciless. The team will be stronger for it.
```

Save the Devil's Advocate output to: `./reports/devils-advocate-v1.md`

---

## PHASE 3: Revision (Launch ALL 6 agents in parallel, each with their critique)

Resume each agent from Phase 1 (using the agent ID from Phase 1) and provide them with:
1. Their specific critique from the Devil's Advocate
2. The cross-cutting attacks section
3. The kill list (so they know which of their ideas are targeted)
4. The "Questions the team must answer" section

Each revised agent gets this prompt template (customize per agent):

```
You are being RESUMED for a second round. The Devil's Advocate has reviewed your report
and the reports of all 5 other agents. Here is the feedback:

=== YOUR SPECIFIC CRITIQUE ===
[Insert the per-agent critique for this agent from the Devil's Advocate output]

=== CROSS-CUTTING ATTACKS ===
[Insert the full cross-cutting attacks section]

=== KILL LIST ===
[Insert the full kill list]

=== HARD QUESTIONS ===
[Insert the 10 hard questions]

YOUR TASK: Produce a REVISED report that:

1. RESPONDS to every specific critique. For each attack, either:
   a) Concede the point and remove/weaken the claim, OR
   b) Defend with NEW evidence (cite a paper, show a benchmark, provide a calculation)
   You may NOT simply restate the original claim more confidently.

2. ADDRESSES the cross-cutting attacks relevant to your domain.

3. For any of YOUR ideas on the kill list:
   a) Accept the kill and remove the idea, OR
   b) Provide a concrete 2-week implementation plan proving it's feasible

4. ANSWERS any of the 10 hard questions relevant to your area.

5. ADDS a new section: "RISK REGISTER" — List the top 3 risks to your approach and
   concrete mitigation strategies. No hand-waving. Specific fallback plans.

6. ADDS a new section: "MINIMUM VIABLE EXPERIMENT" — What's the simplest experiment
   (runnable in 1 week by 1 person) that would validate or invalidate your core claims?

7. MARKS every claim as one of:
   [PROVEN] — Supported by published benchmarks or replicated results
   [EVIDENCED] — Supported by at least one paper or credible report
   [SPECULATIVE] — Reasonable hypothesis without direct evidence
   [ASPIRATIONAL] — We think this might work but have no evidence

The revised report should be SHORTER and STRONGER than the original. Cut fluff. Keep substance.
```

Save revised reports to: `./reports/agent-{N}-{name}-v2.md`

---

## PHASE 4: Final Devil's Advocate Pass (shorter, focused)

Launch the Devil's Advocate one more time to review the revised reports:

```
You are the DEVIL'S ADVOCATE, Round 2. You previously critiqued 6 research reports.
The agents have revised their work in response. Read all 6 revised reports.

This time, be SHORTER and FOCUSED:

1. SCORECARD: For each agent, did they adequately address your critiques?
   Rate: ADDRESSED / PARTIALLY ADDRESSED / IGNORED for each critique point.

2. REMAINING WEAKNESSES: What still isn't convincing? (Keep it to top 3 per agent max.)

3. STRONGEST SURVIVING IDEAS: Which ideas GAINED strength through the revision process?
   These are the ideas that withstood criticism and came back stronger.

4. CONFIDENCE ASSESSMENT: On a scale of 1-10, how confident are you that this project
   can produce meaningful results in 3-6 months? Explain your rating.

5. FINAL RECOMMENDATION: GO / CONDITIONAL GO / NO-GO
   If CONDITIONAL GO: What conditions must be met?
   If NO-GO: What fundamental problem remains unsolved?

6. THE ONE THING: If the team can only do ONE thing, what should it be?
```

Save to: `./reports/devils-advocate-v2.md`

---

## PHASE 5: Synthesis (Final report combining everything)

Launch the Synthesizer agent with access to ALL files:

```
You are the SYNTHESIZER. You have access to:
- 6 original reports (v1)
- Devil's Advocate Round 1
- 6 revised reports (v2)
- Devil's Advocate Round 2 (with scorecard and confidence rating)

Produce the FINAL research survey document. Structure it as:

## 1. Executive Summary
- The core idea, in 3 sentences
- Devil's Advocate confidence rating and conditions
- Top 3 approaches that survived scrutiny

## 2. Ideas That Survived Scrutiny
For each surviving idea:
- What it is
- Evidence supporting it [PROVEN/EVIDENCED/SPECULATIVE]
- Devil's Advocate's strongest attack against it
- Why it survived anyway
- Minimum viable experiment to validate

## 3. Ideas That Were Killed (and Why)
Brief list with reasons. Important for preventing future team members from re-proposing them.

## 4. The Honest Research Roadmap
Phase 1 (Weeks 1-4): [Only validated, feasible steps]
Phase 2 (Weeks 5-10): [Core innovation, with explicit go/no-go gates]
Phase 3 (Weeks 11-14): [Evaluation, with pre-registered success criteria]

Each phase must have:
- GO/NO-GO GATE: What result would cause us to pivot or stop?
- MINIMUM VIABLE DELIVERABLE: What's the least we can produce?
- RISK MITIGATION: What's the fallback if this fails?

## 5. Risk Register (Combined)
Top 10 risks across the entire project, ordered by severity × likelihood

## 6. The "Day 1 Experiment"
The single most important experiment to run first. Detailed enough that someone
could start it tomorrow: exact tools, data, steps, expected outcome, success criteria.

## 7. Prioritized Reading List (Top 15 papers)
Only papers that directly inform implementation decisions. No "nice to know" papers.

## 8. Minimum Viable Tech Stack
Only tools that are proven and necessary. No "we might also use..."

## 9. Open Questions
Honest list of things the team still doesn't know and needs to figure out.

## 10. Appendix: Full Debate Trail
For each major idea, show: Original claim → Devil's attack → Agent's defense → Verdict

Save to: ./midiforge-research-survey-final.md
```

---

## PHASE 6: Verification

After the Synthesizer finishes:

1. Spot-check 5-10 URLs with WebFetch to verify they're real
2. Verify that every idea marked [PROVEN] actually has a supporting citation
3. Verify the "Day 1 Experiment" is truly executable with stated tools
4. Add word count and generation metadata at the bottom

Save the verified final document to: `./midiforge-research-survey-final.md`
Print a summary of the Devil's Advocate confidence rating + top 3 surviving ideas to console.
````

---

## How This Differs From v1

| Aspect | v1 (Original) | v2 (With Devil's Advocate) |
|--------|---------------|---------------------------|
| Phases | 3 (Research → Synthesis → Verify) | 6 (Research → Attack → Revise → Re-attack → Synthesize → Verify) |
| Quality control | None during research | Adversarial critique forces evidence-based revision |
| Idea filtering | All ideas treated equally | Kill list removes weak ideas; survivors are tagged |
| Confidence | Implicit | Explicit 1-10 rating with GO/NO-GO recommendation |
| Evidence rigor | Claims without grading | Every claim tagged [PROVEN/EVIDENCED/SPECULATIVE/ASPIRATIONAL] |
| Risk awareness | Mentioned in passing | Formal risk register with mitigation plans |
| First experiment | Not specified | Detailed "Day 1 Experiment" with exact steps |
| Debate trail | None | Full claim → attack → defense → verdict appendix |

## Estimated Cost & Runtime

| Phase | Agents | Estimated Time | Estimated Cost |
|-------|--------|---------------|----------------|
| Phase 1: Research | 6 parallel | 3-5 min | $2-4 |
| Phase 2: Devil's Advocate | 1 | 2-3 min | $0.50-1 |
| Phase 3: Revision | 6 parallel | 3-5 min | $2-4 |
| Phase 4: Devil's Advocate v2 | 1 | 1-2 min | $0.25-0.50 |
| Phase 5: Synthesis | 1 | 2-3 min | $0.50-1 |
| Phase 6: Verification | 1 | 1-2 min | $0.25-0.50 |
| **Total** | **16 agent calls** | **~12-20 min** | **~$5.50-11** |

## Tips

1. **Use `model: "opus"` for the Devil's Advocate** for the sharpest critiques. Use `model: "sonnet"` for research agents to save cost.

2. **To make it even more adversarial**, add a second Devil's Advocate with a different persona:
   ```
   Add Agent 7b — "The Pragmatist": A senior engineering manager who only cares about
   "can we ship this?" Attacks anything that can't be demoed in 2 weeks.
   ```

3. **Save as a reusable workflow** in `CLAUDE.md`:
   ```
   When I say "research sweep", run the MIDIForge Agent Team v2 prompt.
   When I say "devil's advocate [topic]", run just the Devil's Advocate on that topic.
   When I say "deep dive [agent]", resume that agent for deeper research.
   ```

4. **For even deeper iteration**, add Phase 3b where agents can challenge EACH OTHER's reports
   (not just respond to the Devil's Advocate). This creates a peer-review dynamic.
