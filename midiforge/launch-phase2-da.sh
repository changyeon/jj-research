#!/usr/bin/env bash
# MIDIForge v2 — Phase 2: Devil's Advocate Round 1

SESSION="midiforge"
BASE="/Users/changyeon/Workspace/research/midiforge"
PROMPTS="$BASE/prompts"
REPORTS="$BASE/reports"

# Verify all Phase 1 reports exist
for f in \
  "$REPORTS/agent-1-transcription-v1.md" \
  "$REPORTS/agent-2-rl-v1.md" \
  "$REPORTS/agent-3-vsti-v1.md" \
  "$REPORTS/agent-4-codec-v1.md" \
  "$REPORTS/agent-5-eval-v1.md" \
  "$REPORTS/agent-6-wildcard-v1.md"; do
  if [ ! -s "$f" ]; then
    echo "ERROR: Missing or empty: $f"
    echo "Wait for Phase 1 to complete before running Phase 2."
    exit 1
  fi
done

echo "All Phase 1 reports found. Launching Devil's Advocate Round 1..."
tmux select-window -t "$SESSION:devils-advocate-1"
tmux send-keys -t "$SESSION:devils-advocate-1" \
  "echo '=== Phase 2: Devil'\''s Advocate Round 1 ==='; claude -p \"\$(cat $PROMPTS/agent-7-devils-advocate.md)\" --dangerously-skip-permissions 2>&1 | tee $REPORTS/devils-advocate-v1.md; echo '✓ DA Round 1 done'" Enter

echo "DA Round 1 launched in window 'devils-advocate-1'."
echo "When done, run: bash $BASE/launch-phase3-revisions.sh"
