#!/bin/bash
# Teardown of anything a step left running. Always the last call of a load/bench step.
# Kills the recorded process group, then by exact process name (never -f: that matches this script).
# Usage: clean-sweep.sh      (CHILD_PGID from the same shell, or set it: CHILD_PGID=12345 clean-sweep.sh)
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
guard_self "$T_READ" "$@"
sweep
echo "leftover ports:"; ss -ltnp 2>/dev/null | grep -E ":($GPORT|$LLM_PORT|$EMB_PORT|$ARM_PORT)\b" || echo "  none"
echo "MemAvailable: $(mem) GiB"
