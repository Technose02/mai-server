#!/bin/bash
# The gate every weights-loading step must pass. Usage: safety.sh <declared memory-gib of the load>
# Exits non-zero when the load must not start. Compile-only steps do not need it.
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
guard_self "$T_READ" "$@"
need=${1:-0}
assert_no_backend || exit 1
assert_ports_free || exit 1
ladder "$need" || exit 1
echo "SAFE: $(mem) GiB available, swap $(swap_pct)%, no backend, probe ports free (reserve ${RESERVE} GiB)"
