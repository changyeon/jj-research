#!/usr/bin/env bash
# MIDIForge v2 — Adversarial Research Team Launcher
# Sets up a tmux session with one pane per agent across all 6 phases.

set -e

SESSION="midiforge"
BASE="/Users/changyeon/Workspace/research/midiforge"
PROMPTS="$BASE/prompts"
REPORTS="$BASE/reports"

# Kill existing session if present
tmux kill-session -t "$SESSION" 2>/dev/null || true

# ── Window 0: Orchestrator ─────────────────────────────────────────────────
tmux new-session -d -s "$SESSION" -n "orchestrator" -x 220 -y 50
tmux send-keys -t "$SESSION:orchestrator" \
  "echo '╔══════════════════════════════════════════╗'
   echo '║   MIDIForge v2 — Orchestrator           ║'
   echo '║   Watching: $REPORTS                    ║'
   echo '╚══════════════════════════════════════════╝'
   watch -n 2 'echo \"=== Reports ===\"; ls -lh $REPORTS 2>/dev/null || echo \"(none yet)\"'" Enter

# ── Window 1: Phase 1 — 6 Research Agents ─────────────────────────────────
tmux new-window -t "$SESSION" -n "phase1"

# Pane layout: 3 columns × 2 rows
# Start in pane 0 (agent 1), split to make 6 panes
tmux send-keys -t "$SESSION:phase1.0" "printf '\033]2;AMT Scout\033\\\\'; echo '[Agent 1 — Transcription Scout]'; echo 'Run: claude -p \"\$(cat $PROMPTS/agent-1-transcription.md)\" --dangerously-skip-permissions | tee $REPORTS/agent-1-transcription-v1.md'" Enter

tmux split-window -t "$SESSION:phase1.0" -h
tmux send-keys -t "$SESSION:phase1.1" "printf '\033]2;RL Strategist\033\\\\'; echo '[Agent 2 — RL Strategist]'; echo 'Run: claude -p \"\$(cat $PROMPTS/agent-2-rl.md)\" --dangerously-skip-permissions | tee $REPORTS/agent-2-rl-v1.md'" Enter

tmux split-window -t "$SESSION:phase1.1" -h
tmux send-keys -t "$SESSION:phase1.2" "printf '\033]2;VSTi Engineer\033\\\\'; echo '[Agent 3 — VSTi Engineer]'; echo 'Run: claude -p \"\$(cat $PROMPTS/agent-3-vsti.md)\" --dangerously-skip-permissions | tee $REPORTS/agent-3-vsti-v1.md'" Enter

tmux select-pane -t "$SESSION:phase1.0"
tmux split-window -t "$SESSION:phase1.0" -v
tmux send-keys -t "$SESSION:phase1.3" "printf '\033]2;Codec Explorer\033\\\\'; echo '[Agent 4 — Codec Explorer]'; echo 'Run: claude -p \"\$(cat $PROMPTS/agent-4-codec.md)\" --dangerously-skip-permissions | tee $REPORTS/agent-4-codec-v1.md'" Enter

tmux select-pane -t "$SESSION:phase1.1"
tmux split-window -t "$SESSION:phase1.1" -v
tmux send-keys -t "$SESSION:phase1.4" "printf '\033]2;Eval Architect\033\\\\'; echo '[Agent 5 — Eval Architect]'; echo 'Run: claude -p \"\$(cat $PROMPTS/agent-5-eval.md)\" --dangerously-skip-permissions | tee $REPORTS/agent-5-eval-v1.md'" Enter

tmux select-pane -t "$SESSION:phase1.2"
tmux split-window -t "$SESSION:phase1.2" -v
tmux send-keys -t "$SESSION:phase1.5" "printf '\033]2;Wildcard\033\\\\'; echo '[Agent 6 — Wildcard Thinker]'; echo 'Run: claude -p \"\$(cat $PROMPTS/agent-6-wildcard.md)\" --dangerously-skip-permissions | tee $REPORTS/agent-6-wildcard-v1.md'" Enter

tmux select-layout -t "$SESSION:phase1" tiled

# ── Window 2: Phase 2 — Devil's Advocate v1 ───────────────────────────────
tmux new-window -t "$SESSION" -n "devils-advocate-1"
tmux send-keys -t "$SESSION:devils-advocate-1" \
  "echo '[Phase 2 — Devil'\''s Advocate Round 1]'
   echo 'Waits for all 6 Phase 1 reports, then runs.'
   echo ''
   echo 'Run when Phase 1 complete:'
   echo 'claude -p \"\$(cat $PROMPTS/agent-7-devils-advocate.md)\" --dangerously-skip-permissions | tee $REPORTS/devils-advocate-v1.md'" Enter

# ── Window 3: Phase 3 — 6 Revision Agents ─────────────────────────────────
tmux new-window -t "$SESSION" -n "phase3-revisions"

tmux send-keys -t "$SESSION:phase3-revisions.0" "echo '[Agent 1 Revision — Transcription v2]'; echo 'Run after DA v1:'; echo 'claude -p \"\$(cat $PROMPTS/agent-1-transcription-v2.md)\" --dangerously-skip-permissions | tee $REPORTS/agent-1-transcription-v2.md'" Enter

tmux split-window -t "$SESSION:phase3-revisions.0" -h
tmux send-keys -t "$SESSION:phase3-revisions.1" "echo '[Agent 2 Revision — RL v2]'; echo 'Run after DA v1:'; echo 'claude -p \"\$(cat $PROMPTS/agent-2-rl-v2.md)\" --dangerously-skip-permissions | tee $REPORTS/agent-2-rl-v2.md'" Enter

tmux split-window -t "$SESSION:phase3-revisions.1" -h
tmux send-keys -t "$SESSION:phase3-revisions.2" "echo '[Agent 3 Revision — VSTi v2]'; echo 'Run after DA v1:'; echo 'claude -p \"\$(cat $PROMPTS/agent-3-vsti-v2.md)\" --dangerously-skip-permissions | tee $REPORTS/agent-3-vsti-v2.md'" Enter

tmux select-pane -t "$SESSION:phase3-revisions.0"
tmux split-window -t "$SESSION:phase3-revisions.0" -v
tmux send-keys -t "$SESSION:phase3-revisions.3" "echo '[Agent 4 Revision — Codec v2]'; echo 'Run after DA v1:'; echo 'claude -p \"\$(cat $PROMPTS/agent-4-codec-v2.md)\" --dangerously-skip-permissions | tee $REPORTS/agent-4-codec-v2.md'" Enter

tmux select-pane -t "$SESSION:phase3-revisions.1"
tmux split-window -t "$SESSION:phase3-revisions.1" -v
tmux send-keys -t "$SESSION:phase3-revisions.4" "echo '[Agent 5 Revision — Eval v2]'; echo 'Run after DA v1:'; echo 'claude -p \"\$(cat $PROMPTS/agent-5-eval-v2.md)\" --dangerously-skip-permissions | tee $REPORTS/agent-5-eval-v2.md'" Enter

tmux select-pane -t "$SESSION:phase3-revisions.2"
tmux split-window -t "$SESSION:phase3-revisions.2" -v
tmux send-keys -t "$SESSION:phase3-revisions.5" "echo '[Agent 6 Revision — Wildcard v2]'; echo 'Run after DA v1:'; echo 'claude -p \"\$(cat $PROMPTS/agent-6-wildcard-v2.md)\" --dangerously-skip-permissions | tee $REPORTS/agent-6-wildcard-v2.md'" Enter

tmux select-layout -t "$SESSION:phase3-revisions" tiled

# ── Window 4: Phase 4 — Devil's Advocate v2 ───────────────────────────────
tmux new-window -t "$SESSION" -n "devils-advocate-2"
tmux send-keys -t "$SESSION:devils-advocate-2" \
  "echo '[Phase 4 — Devil'\''s Advocate Round 2 (Scorecard)]'
   echo ''
   echo 'Run when Phase 3 revisions complete:'
   echo 'claude -p \"\$(cat $PROMPTS/agent-7-devils-advocate-v2.md)\" --dangerously-skip-permissions | tee $REPORTS/devils-advocate-v2.md'" Enter

# ── Window 5: Phase 5 — Synthesizer ───────────────────────────────────────
tmux new-window -t "$SESSION" -n "synthesizer"
tmux send-keys -t "$SESSION:synthesizer" \
  "echo '[Phase 5 — Synthesizer (Final Report)]'
   echo ''
   echo 'Run when DA v2 complete:'
   echo 'claude -p \"\$(cat $PROMPTS/agent-8-synthesizer.md)\" --dangerously-skip-permissions | tee $BASE/midiforge-research-survey-final.md'" Enter

# ── Focus on Phase 1 to start ─────────────────────────────────────────────
tmux select-window -t "$SESSION:phase1"
tmux select-pane -t "$SESSION:phase1.0"

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║   MIDIForge v2 tmux session ready: '$SESSION'        ║"
echo "╠══════════════════════════════════════════════════════╣"
echo "║  Win 0  orchestrator      — file watcher             ║"
echo "║  Win 1  phase1            — 6 research agents        ║"
echo "║  Win 2  devils-advocate-1 — DA Round 1               ║"
echo "║  Win 3  phase3-revisions  — 6 revision agents        ║"
echo "║  Win 4  devils-advocate-2 — DA Round 2 scorecard     ║"
echo "║  Win 5  synthesizer       — final report             ║"
echo "╠══════════════════════════════════════════════════════╣"
echo "║  Attach: tmux attach -t $SESSION                     ║"
echo "╚══════════════════════════════════════════════════════╝"
