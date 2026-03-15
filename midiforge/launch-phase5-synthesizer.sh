#!/usr/bin/env bash
# MIDIForge v2 — Phase 5: Synthesizer (Final Report)

SESSION="midiforge"
BASE="/Users/changyeon/Workspace/research/midiforge"
PROMPTS="$BASE/prompts"

if [ ! -s "$BASE/reports/devils-advocate-v2.md" ]; then
  echo "ERROR: DA Round 2 not complete."
  exit 1
fi

echo "Launching Synthesizer — final report..."
tmux select-window -t "$SESSION:synthesizer"
tmux send-keys -t "$SESSION:synthesizer" \
  "echo '=== Phase 5: Synthesizer ==='; claude -p \"\$(cat $PROMPTS/agent-8-synthesizer.md)\" --dangerously-skip-permissions 2>&1 | tee $BASE/midiforge-research-survey-final.md; echo '✓ FINAL REPORT DONE: $BASE/midiforge-research-survey-final.md'" Enter

echo "Synthesizer launched. Final report will be at:"
echo "  $BASE/midiforge-research-survey-final.md"
