#!/usr/bin/env bash
# Example script trigger: checks free space on / and fires if under 10%.
set -euo pipefail
pct=$(df --output=pcent / | tail -n 1 | tr -dc '0-9')
if (( pct >= 90 )); then
  echo "{\"fire\": true, \"text\": \"Root disk is ${pct}% full.\"}"
else
  echo "{\"fire\": false, \"text\": \"Root disk is ${pct}% used (ok).\"}"
fi
