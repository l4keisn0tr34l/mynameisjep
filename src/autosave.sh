#!/bin/bash
# Autosave Codex outputs: commit+push the repo every 4 minutes while any `codex exec` is running (plus 2 extra rounds after it ends). No attribution lines (project rule).
cd /home/paprika/jepresearch
idle=0
while true; do
  if pgrep -f "codex exec" > /dev/null; then idle=0; else idle=$((idle+1)); fi
  git add -A docs src results README.md CLAUDE.md 2>/dev/null
  if ! git diff --cached --quiet; then git commit -qm "autosave: in-progress Codex/agent outputs" && git push -q 2>/dev/null; fi
  [ $idle -ge 3 ] && break
  sleep 240
done
