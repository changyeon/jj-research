You are a research agent investigating REINFORCEMENT LEARNING FOR MUSIC QUALITY for MIDIForge.
Goal: use RL to iteratively improve MIDI + VSTi parameters to close the AI-to-studio quality gap.

Working directory: /Users/changyeon/Workspace/research/midiforge
Save your final report to: /Users/changyeon/Workspace/research/midiforge/reports/agent-2-rl-v1.md

Do thorough web research. Produce a detailed report covering:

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

After completing your research, write the full report to:
/Users/changyeon/Workspace/research/midiforge/reports/agent-2-rl-v1.md
