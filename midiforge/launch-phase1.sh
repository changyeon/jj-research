#!/usr/bin/env bash
# MIDIForge v2 — Phase 1 launcher
# Fires all 6 research agents in parallel inside their tmux panes.

SESSION="midiforge"
BASE="/Users/changyeon/Workspace/research/midiforge"
PROMPTS="$BASE/prompts"
REPORTS="$BASE/reports"

echo "Launching Phase 1: 6 research agents in parallel..."

# Agent 1 — Transcription Scout (pane 0)
tmux send-keys -t "$SESSION:phase1.0" "" Enter  # clear
tmux send-keys -t "$SESSION:phase1.0" \
  "echo '=== Agent 1: Transcription Scout ==='; claude -p \"\$(cat $PROMPTS/agent-1-transcription.md)\" --dangerously-skip-permissions 2>&1 | tee $REPORTS/agent-1-transcription-v1.md; echo '✓ Agent 1 done'" Enter

# Agent 2 — RL Strategist (pane 1)
tmux send-keys -t "$SESSION:phase1.1" "" Enter
tmux send-keys -t "$SESSION:phase1.1" \
  "echo '=== Agent 2: RL Strategist ==='; claude -p \"\$(cat $PROMPTS/agent-2-rl.md)\" --dangerously-skip-permissions 2>&1 | tee $REPORTS/agent-2-rl-v1.md; echo '✓ Agent 2 done'" Enter

# Agent 3 — VSTi Engineer (pane 2)
tmux send-keys -t "$SESSION:phase1.2" "" Enter
tmux send-keys -t "$SESSION:phase1.2" \
  "echo '=== Agent 3: VSTi Engineer ==='; claude -p \"\$(cat $PROMPTS/agent-3-vsti.md)\" --dangerously-skip-permissions 2>&1 | tee $REPORTS/agent-3-vsti-v1.md; echo '✓ Agent 3 done'" Enter

# Agent 4 — Codec Explorer (pane 3)
tmux send-keys -t "$SESSION:phase1.3" "" Enter
tmux send-keys -t "$SESSION:phase1.3" \
  "echo '=== Agent 4: Codec Explorer ==='; claude -p \"\$(cat $PROMPTS/agent-4-codec.md)\" --dangerously-skip-permissions 2>&1 | tee $REPORTS/agent-4-codec-v1.md; echo '✓ Agent 4 done'" Enter

# Agent 5 — Eval Architect (pane 4)
tmux send-keys -t "$SESSION:phase1.4" "" Enter
tmux send-keys -t "$SESSION:phase1.4" \
  "echo '=== Agent 5: Eval Architect ==='; claude -p \"\$(cat $PROMPTS/agent-5-eval.md)\" --dangerously-skip-permissions 2>&1 | tee $REPORTS/agent-5-eval-v1.md; echo '✓ Agent 5 done'" Enter

# Agent 6 — Wildcard Thinker (pane 5)
tmux send-keys -t "$SESSION:phase1.5" "" Enter
tmux send-keys -t "$SESSION:phase1.5" \
  "echo '=== Agent 6: Wildcard Thinker ==='; claude -p \"\$(cat $PROMPTS/agent-6-wildcard.md)\" --dangerously-skip-permissions 2>&1 | tee $REPORTS/agent-6-wildcard-v1.md; echo '✓ Agent 6 done'" Enter

echo "Phase 1 launched. Watch progress in: tmux attach -t $SESSION"
echo ""
echo "When all 6 panes show '✓ done', run Phase 2:"
echo "  bash $BASE/launch-phase2-da.sh"
