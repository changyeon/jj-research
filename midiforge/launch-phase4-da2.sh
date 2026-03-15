#!/usr/bin/env bash
# MIDIForge v2 — Phase 4: Devil's Advocate Round 2

SESSION="midiforge"
BASE="/Users/changyeon/Workspace/research/midiforge"
PROMPTS="$BASE/prompts"
REPORTS="$BASE/reports"

for f in \
  "$REPORTS/agent-1-transcription-v2.md" \
  "$REPORTS/agent-2-rl-v2.md" \
  "$REPORTS/agent-3-vsti-v2.md" \
  "$REPORTS/agent-4-codec-v2.md" \
  "$REPORTS/agent-5-eval-v2.md" \
  "$REPORTS/agent-6-wildcard-v2.md"; do
  if [ ! -s "$f" ]; then
    echo "ERROR: Missing or empty: $f"
    exit 1
  fi
done

echo "Launching DA Round 2 (scorecard)..."
tmux select-window -t "$SESSION:devils-advocate-2"
tmux send-keys -t "$SESSION:devils-advocate-2" \
  "echo '=== Phase 4: Devil'\''s Advocate Round 2 ==='; claude -p \"\$(cat $PROMPTS/agent-7-devils-advocate-v2.md)\" --dangerously-skip-permissions 2>&1 | tee $REPORTS/devils-advocate-v2.md; echo '✓ DA Round 2 done'" Enter

echo "DA Round 2 launched. When done, run: bash $BASE/launch-phase5-synthesizer.sh"
