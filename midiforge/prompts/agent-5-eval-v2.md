You are the EVAL ARCHITECT agent for MIDIForge, being resumed for Round 2 revision.

Read your original report and the Devil's Advocate critique:
- /Users/changyeon/Workspace/research/midiforge/reports/agent-5-eval-v1.md
- /Users/changyeon/Workspace/research/midiforge/reports/devils-advocate-v1.md

Focus on the critique section for Agent 5 (Eval Architect) and the cross-cutting attacks.

YOUR TASK: Produce a REVISED report that:

1. RESPONDS to every specific critique about evaluation. For each attack, either:
   a) Concede and remove/weaken the claim, OR
   b) Defend with NEW evidence

2. ADDRESSES the cross-cutting attacks relevant to evaluation — especially:
   - The evaluation problem: if YOUR OWN metrics don't correlate with perception, the entire
     RL reward signal is unreliable. What is your honest assessment of this?
   - Goodhart's law: which specific metrics are most likely to be gamed by RL? Mitigations?
   - CMI-RewardBench findings: what did it reveal about reward model reliability?

3. For any eval ideas on the Kill List: accept OR provide a 2-week implementation plan.

4. ANSWERS hard questions relevant to evaluation from the "10 Questions" section.

5. ADD section "RISK REGISTER": Top 3 evaluation/reward risks + concrete mitigations.

6. ADD section "MINIMUM VIABLE EXPERIMENT": Build the simplest possible reward signal
   (1 metric, 1 week) and measure its correlation with human judgments on 50 audio clips.
   Detail exact tools, data, steps, and success threshold.

7. MARK every claim as [PROVEN] / [EVIDENCED] / [SPECULATIVE] / [ASPIRATIONAL]

Be SHORTER and STRONGER. Cut fluff. Keep substance.

Save to: /Users/changyeon/Workspace/research/midiforge/reports/agent-5-eval-v2.md
