#!/bin/bash
# run_agent.sh — Run N tasks from TASKS.md sequentially with Claude Code
# Usage: ./run_agent.sh [number_of_tasks]  (default: 1)
#
# Each run:
#   1. Reads TASKS.md, picks the next unchecked task
#   2. Plans approach with extended thinking
#   3. Implements it, tests it
#   4. Checks it off and updates CLAUDE.md
#   5. Exits → fresh context for next task
#
# Reusable: just run it again later, it picks up where it left off.

NUM_TASKS=${1:-1}

PROMPT='You are working on the rl-evo project.

1. Read TASKS.md and find the FIRST unchecked task (line starting with "- [ ]").
2. Use extended thinking to plan your approach before writing any code.
3. Execute that task fully — write the code, make sure it runs without errors.
4. When done:
   a. Check off the completed task in TASKS.md (change "- [ ]" to "- [x]").
   b. Update the "What'\''s Done" section in CLAUDE.md.
   c. If you made any design decisions that differ from CLAUDE.md, update it.
5. Stop after completing this ONE task. Do not continue to the next task.'

echo "=========================================="
echo "  run_agent — running $NUM_TASKS task(s)"
echo "=========================================="

for i in $(seq 1 "$NUM_TASKS"); do
  echo ""
  echo "--- Task run $i of $NUM_TASKS ---"
  echo ""

  claude -p "$PROMPT" --allowedTools "Edit,Write,Bash"

  EXIT_CODE=$?
  if [ $EXIT_CODE -ne 0 ]; then
    echo ""
    echo "⚠ Claude Code exited with code $EXIT_CODE on run $i. Stopping."
    exit $EXIT_CODE
  fi

  echo ""
  echo "✓ Run $i complete"

  if [ "$i" -lt "$NUM_TASKS" ]; then
    sleep 3
  fi
done

echo ""
echo "=========================================="
echo "  Done. Completed $NUM_TASKS task run(s)."
echo "  Run './run_agent.sh N' again to continue."
echo "=========================================="