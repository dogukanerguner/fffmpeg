#!/bin/bash
# hls-servers.sh FFFMPEG [DIR] [CASE...]: HLS and DASH in hls.js, Shaka and dash.js (scripts/hls-players.mjs).
# Needs node, npm, Chrome (CHROME=...) and ffmpeg.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ff=$(realpath "$1"); dir=${2:-/tmp/hls-players}; shift; shift || true
mkdir -p "$dir"
( cd "$dir"; [ -f package.json ] || echo '{"private":true}' > package.json
  for i in 1 2 3; do npm install --no-audit --no-fund --ignore-scripts hls.js@1 shaka-player@4 dashjs@5 puppeteer-core@24 > npm.txt 2>&1 && break; sleep 20; done
  for p in hls.js shaka-player dashjs; do node -p "'$p ' + require('./node_modules/$p/package.json').version"; done )
echo "== players"
exec node "$here/hls-players.mjs" "$ff" "$dir" "$@"
