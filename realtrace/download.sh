#!/usr/bin/env bash
# Download the public Mooncake FAST'25 request traces into realtrace/data/.
# Source: https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release/traces
# Each line: timestamp (ms), input_length, output_length, hash_ids (512-token prefix blocks).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data
BASE=https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces
for f in conversation_trace toolagent_trace synthetic_trace; do
  [ -s "data/$f.jsonl" ] || curl -sSL --fail -o "data/$f.jsonl" "$BASE/$f.jsonl"
done
wc -l data/*.jsonl
