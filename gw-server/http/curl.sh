#!/bin/bash
# Scratch client for the gateway's current surface (rewritten 2026-11-16, P5.5/D47).
#
# The admin API is gone: `PUT/GET/DELETE /admin/llamacpp/{llm,embedding}` was withdrawn because it
# started a backend with arbitrary argv, bypassing the agent policy, the D40 activation lock, the §9
# case table and the tracked chat model. What replaces it is the chat route's own commands:
#
#   POST /api/v1/chat/completions with "/model"           -> state readout (no model call)
#   POST /api/v1/chat/completions with "/model <alias>"   -> switch, then the state readout
#   POST /api/v1/chat/completions with "/stop"            -> save the context, stop both backends
#   GET  /v1/models                                       -> every name the catalogue can serve
#
# `source` is the wrong tool for the env file in this shell family (`dash` is /bin/sh here); `set -a`
# plus a dot-source is what actually exports the variables.
set -u
working_dir="$(dirname "$0")"
set -a; . "$working_dir/env.secret"; set +a

BASE_URL="https://${MAI_SERVER_HOST}:${MAI_SERVER_PORT}"
AUTH_HEADER="Authorization: Bearer ${MAI_SERVER_APIKEY}"

# The chat route: `/model` bare reads, `/model <alias>` switches, `/stop` stops.
chat() {
  curl -s -X POST "${BASE_URL}/api/v1/chat/completions" -H "${AUTH_HEADER}" \
    -H 'Content-Type: application/json' \
    --json "$(printf '{"stream":false,"max_tokens":32,"messages":[{"role":"user","content":%s}]}' \
      "$(printf '%s' "$1" | python3 -c 'import json,sys;print(json.dumps(sys.stdin.read()))')")"
}

case "${1:-state}" in
  state)  chat "/model" ;;          # what is tracked, what is loaded, kv on/off
  stop)   chat "/stop" ;;           # saves the current context, then stops both backends
  model)  chat "/model $2" ;;       # switch (and, because it is command-only, answer with the state)
  ask)    chat "$2" ;;              # a real turn on the tracked chat model
  models) curl -s "${BASE_URL}/v1/models" -H "${AUTH_HEADER}" ;;
  *)      printf 'usage: %s [state|stop|models|model <alias>|ask <prompt>]\n' "$0" >&2; exit 2 ;;
esac
echo
