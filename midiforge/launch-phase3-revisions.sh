#!/usr/bin/env bash
# MIDIForge v2 — Phase 3: 6 Revision Agents (parallel)

SESSION="midiforge"
BASE="/Users/changyeon/Workspace/research/midiforge"
PROMPTS="$BASE/prompts"
REPORTS="$BASE/reports"

if [ ! -s "$REPORTS/devils-advocate-v1.md" ]; then
  echo "ERROR: DA Round 1 not complete. Run launch-phase2-da.sh first."
  exit 1
fi

echo "Launching Phase 3: 6 revision agents in parallel..."
tmux select-window -t "$SESSION:phase3-revisions"

tmux send-keys -t "$SESSION:phase3-revisions.0" \
  "echo '=== Agent 1 Revision ==='; claude -p \"\$(cat $PROMPTS/agent-1-transcription-v2.md)\" --dangerously-skip-permissions 2>&1 | tee $REPORTS/agent-1-transcription-v2.md; echo '✓ A1 v2 done'" Enter

tmux send-keys -t "$SESSION:phase3-revisions.1" \
  "echo '=== Agent 2 Revision ==='; claude -p \"\$(cat $PROMPTS/agent-2-rl-v2.md)\" --dangerously-skip-permissions 2>&1 | tee $REPORTS/agent-2-rl-v2.md; echo '✓ A2 v2 done'" Enter

tmux send-keys -t "$SESSION:phase3-revisions.2" \
  "echo '=== Agent 3 Revision ==='; claude -p \"\$(cat $PROMPTS/agent-3-vsti-v2.md)\" --dangerously-skip-permissions 2>&1 | tee $REPORTS/agent-3-vsti-v2.md; echo '✓ A3 v2 done'" Enter

tmux send-keys -t "$SESSION:phase3-revisions.3" \
  "echo '=== Agent 4 Revision ==='; claude -p \"\$(cat $PROMPTS/agent-4-codec-v2.md)\" --dangerously-skip-permissions 2>&1 | tee $REPORTS/agent-4-codec-v2.md; echo '✓ A4 v2 done'" Enter

tmux send-keys -t "$SESSION:phase3-revisions.4" \
  "echo '=== Agent 5 Revision ==='; claude -p \"\$(cat $PROMPTS/agent-5-eval-v2.md)\" --dangerously-skip-permissions 2>&1 | tee $REPORTS/agent-5-eval-v2.md; echo '✓ A5 v2 done'" Enter

tmux send-keys -t "$SESSION:phase3-revisions.5" \
  "echo '=== Agent 6 Revision ==='; claude -p \"\$(cat $PROMPTS/agent-6-wildcard-v2.md)\" --dangerously-skip-permissions 2>&1 | tee $REPORTS/agent-6-wildcard-v2.md; echo '✓ A6 v2 done'" Enter

echo "Phase 3 revisions launched."
echo "When all done, run: bash $BASE/launch-phase4-da2.sh"
