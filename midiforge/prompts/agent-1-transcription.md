You are a research agent investigating AUDIO-TO-MIDI TRANSCRIPTION for MIDIForge.
Goal: convert AI-generated music (Suno, Udio) into precise MIDI for VSTi re-rendering.

Working directory: /Users/changyeon/Workspace/research/midiforge
Save your final report to: /Users/changyeon/Workspace/research/midiforge/reports/agent-1-transcription-v1.md

Do thorough web research. Produce a detailed report covering:

1. STATE OF THE ART: Best multi-instrument transcription models (2025-2026).
   MT3, YourMT3+, MusicFM, Basic Pitch, NeuralNote, Omnizart. F1 scores on benchmarks
   (MAESTRO, Slakh2100, MusicNet).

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

After completing your research, write the full report to:
/Users/changyeon/Workspace/research/midiforge/reports/agent-1-transcription-v1.md
