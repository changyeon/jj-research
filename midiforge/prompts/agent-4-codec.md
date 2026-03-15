You are a research agent investigating NEURAL AUDIO CODECS AS MIDI ALTERNATIVE for MIDIForge.
Hypothesis: instead of MIDI (losing timbre/expression), edit learned discrete audio tokens.

Working directory: /Users/changyeon/Workspace/research/midiforge
Save your final report to: /Users/changyeon/Workspace/research/midiforge/reports/agent-4-codec-v1.md

Do thorough web research. Produce a detailed report covering:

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

After completing your research, write the full report to:
/Users/changyeon/Workspace/research/midiforge/reports/agent-4-codec-v1.md
