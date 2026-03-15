You are a research agent investigating AUDIO QUALITY METRICS AND REWARD MODELS for MIDIForge.
Goal: design a reward signal for RL that accurately captures "studio quality" for music.

Working directory: /Users/changyeon/Workspace/research/midiforge
Save your final report to: /Users/changyeon/Workspace/research/midiforge/reports/agent-5-eval-v1.md

Do thorough web research. Produce a detailed report covering:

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

After completing your research, write the full report to:
/Users/changyeon/Workspace/research/midiforge/reports/agent-5-eval-v1.md
